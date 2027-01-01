//! End-to-end derived-metric requests (issue #64 stage 1) against closed-form solutions computed
//! here independently of any production formula: the one-compartment oral (Bateman) trajectory
//! `C(t) = D*Ka/(V*(Ka-k)) * (exp(-k t) - exp(-Ka t))` with `k = CL/V`.

use mantra_data::compile_event_document;
use mantra_engine::derived_metrics::{
    compute_derived_metrics, BoundaryConvention, CrossingDirection, DerivedMetricReport,
    DerivedMetricRequest, EndpointTarget, EventSide, IndividualEffectSource, IntegrationMethod,
    MetricKind, MetricSpec, MetricStatus, NumericsPolicy, PopulationSpec, SampleInterpolation,
    Scale, TiePolicy, TrajectorySpec, Window, DERIVED_METRIC_REQUEST_SCHEMA,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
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
    DOSE * KA / (V * (KA - k)) * (math::exp(-k * t) - math::exp(-KA * t))
}

fn auc(t: f64) -> f64 {
    let k = CL / V;
    DOSE * KA / (V * (KA - k)) * ((1.0 - math::exp(-k * t)) / k - (1.0 - math::exp(-KA * t)) / KA)
}

fn set_scale(target: &mut mantra_engine::derived_metrics::MetricTarget, scale: Scale) {
    let mantra_engine::derived_metrics::MetricTarget::Endpoint(target) = target else {
        panic!("an endpoint target");
    };
    target.scale = Some(scale);
}

fn request(metrics: Vec<(&str, MetricKind)>, end: f64) -> DerivedMetricRequest {
    DerivedMetricRequest {
        frem_experiment: None,
        series: Vec::new(),
        summary: None,
        schema_version: DERIVED_METRIC_REQUEST_SCHEMA.into(),
        target: EndpointTarget {
            endpoint: SemanticId("DV".into()),
            scale: None,
        }
        .into(),
        trajectory: TrajectorySpec::ContinuousPrediction {
            window: Window { start: 0.0, end },
            event_side: Some(EventSide::After),
            end_event_side: None,
        },
        metrics: metrics
            .into_iter()
            .map(|(id, kind)| MetricSpec {
                series: None,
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
    let tmax = math::ln(KA / k) / (KA - k);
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
    let tmax = math::ln(KA / k) / (KA - k);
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
        end_event_side: None,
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
    set_scale(
        &mut scaled.target,
        Scale {
            factor: 1000.0,
            output_unit: "ug/L".into(),
        },
    );
    let report = run(&scaled);
    assert!((metric(&report, 0, "auc").value.unwrap() - 1000.0 * auc(24.0)).abs() < 1e-3);
    assert_eq!(report.scale.as_ref().unwrap().output_unit, "ug/L");
}

#[test]
fn a_scale_must_be_the_conversion_between_the_endpoint_unit_and_its_output_unit() {
    // The endpoint declares mg/L (issue #71), so `mg/L -> ug/L` is exactly 1000.
    let text = std::str::from_utf8(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .replace(
        r#""prediction": "central_concentration", "#,
        r#""prediction": "central_concentration", "unit": {"symbol": "mg/L"}, "#,
    );
    let model = load_model_package(text.as_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let (_, population, hash) = fixture();
    let attempt = |factor: f64, unit: &str| {
        let mut scaled = request(vec![("cmax", MetricKind::Maximum)], 24.0);
        set_scale(
            &mut scaled.target,
            Scale {
                factor,
                output_unit: unit.into(),
            },
        );
        compute_derived_metrics(
            &model,
            &population,
            &scaled,
            &RuntimePolicy::default(),
            &hash,
        )
    };
    assert!(attempt(1000.0, "ug/L").is_ok());
    assert!(attempt(1000.0, "ng/mL").is_ok());
    let wrong_factor = attempt(100.0, "ug/L").unwrap_err().to_string();
    assert!(wrong_factor.contains("does not convert"), "{wrong_factor}");
    let wrong_dimension = attempt(1000.0, "ug").unwrap_err().to_string();
    assert!(wrong_dimension.contains("dimension"), "{wrong_dimension}");
    let not_ucum = attempt(1000.0, "ug*h").unwrap_err().to_string();
    assert!(not_ucum.contains("output_unit"), "{not_ucum}");
}

#[test]
fn a_scale_may_cross_a_declared_molar_mass_and_is_still_checked() {
    // Issue #240: the endpoint in mg of morphine per litre under the opioid definitions; a molar
    // output is the declared conversion `1e6 / 285.34`, and an untagged output is no conversion.
    let mut value: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let model = &mut value["scientific_model"];
    model["unit_definitions"] = serde_json::from_slice(include_bytes!(
        "../../../fixtures/opioids.unit-definitions.json"
    ))
    .unwrap();
    model["endpoints"][0]["unit"] = serde_json::json!({"symbol": "mg{morphine}/L"});
    for p in model["parameters"].as_array_mut().unwrap() {
        if p["id"] == "SIGMA_ADD" {
            p["unit"] = serde_json::json!({"symbol": "mg{morphine}/L"});
        }
    }
    let model = load_model_package(value.to_string().as_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let (_, population, hash) = fixture();
    let attempt = |factor: f64, unit: &str| {
        let mut scaled = request(vec![("cmax", MetricKind::Maximum)], 24.0);
        set_scale(
            &mut scaled.target,
            Scale {
                factor,
                output_unit: unit.into(),
            },
        );
        compute_derived_metrics(
            &model,
            &population,
            &scaled,
            &RuntimePolicy::default(),
            &hash,
        )
    };
    attempt(1e6 / 285.34, "nmol{morphine}/L").unwrap();
    attempt(1000.0, "ug{morphine}/L").unwrap();
    let wrong = attempt(1e6 / 285.0, "nmol{morphine}/L")
        .unwrap_err()
        .to_string();
    assert!(wrong.contains("does not convert"), "{wrong}");
    for untagged in ["nmol/L", "mg/L"] {
        let error = attempt(1.0, untagged).unwrap_err().to_string();
        assert!(
            error.contains("no declared conversion"),
            "{untagged}: {error}"
        );
    }
}

#[test]
fn an_explicit_individual_eta_moves_the_trajectory_the_typical_one_does_not() {
    let (model, population, hash) = fixture();
    let typical = run(&request(vec![("auc", MetricKind::Integral)], 24.0));
    let mut individual = request(vec![("auc", MetricKind::Integral)], 24.0);
    individual.population = PopulationSpec::Individual {
        source: IndividualEffectSource::Explicit {
            eta: vec![0.0, 0.0, 0.0],
            occasion: Vec::new(),
            period: Vec::new(),
            group: Vec::new(),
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
            eta: vec![math::ln(2.0_f64), 0.0, 0.0],
            occasion: Vec::new(),
            period: Vec::new(),
            group: Vec::new(),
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
        * ((1.0 - math::exp(-k * 24.0)) / k - (1.0 - math::exp(-KA * 24.0)) / KA);
    assert!((metric(&moved, 0, "auc").value.unwrap() - expected).abs() < 1e-6);
}

#[test]
fn unseeded_layers_and_missing_parameter_draws_are_explicit_errors_not_defaults() {
    let (model, population, hash) = fixture();
    // A stochastic layer without an explicit seed, and a parameter-uncertainty request without
    // outer draws, are refused rather than defaulted.
    let mut unseeded = request(vec![("auc", MetricKind::Integral)], 24.0);
    unseeded.population = PopulationSpec::Population {
        draws: 5,
        quantiles: vec![],
        seed: None,
    };
    let error = compute_derived_metrics(
        &model,
        &population,
        &unseeded,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("seed"), "{error}");
    let mut uncertainty = request(vec![("auc", MetricKind::Integral)], 24.0);
    uncertainty.population = PopulationSpec::ParameterUncertainty {
        variability_draws: 2,
        quantiles: vec![],
        seed: Some(1),
    };
    let error = compute_derived_metrics(
        &model,
        &population,
        &uncertainty,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("parameter draws"), "{error}");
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

// ---------------------------------------------------------------------------------------------
// Stage 2: population and parameter-uncertainty layers
// ---------------------------------------------------------------------------------------------

use mantra_engine::derived_metrics::{
    compute_derived_metrics_with_parameter_draws, ParameterDraw, ParameterDraws,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;

fn population_request(draws: usize, seed: u64) -> DerivedMetricRequest {
    let mut request = request(
        vec![
            ("auc", MetricKind::Integral),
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
    request.population = PopulationSpec::Population {
        draws,
        quantiles: vec![0.05, 0.5, 0.95],
        seed: Some(seed),
    };
    request
}

fn summary<'a>(
    report: &'a DerivedMetricReport,
    subject: &str,
    metric: &str,
) -> &'a mantra_engine::derived_metrics::PopulationSummary {
    report
        .population_summaries
        .iter()
        .find(|s| s.subject.0 == subject && s.metric_id == metric)
        .unwrap()
}

/// Box-Muller standard normals from an independent generator (not MANTRA's keyed streams).
fn independent_etas(count: usize, seed: u64) -> Vec<[f64; 3]> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut normal = || {
        let (u1, u2): (f64, f64) = (rng.random_range(1e-12..1.0), rng.random());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    };
    // Omega = [[0.09, 0.01, 0], [0.01, 0.09, 0], [0, 0, 0.16]] (the fixture's own IIV block).
    let l11 = 0.09_f64.sqrt();
    let l21 = 0.01 / l11;
    let l22 = (0.09 - l21 * l21).sqrt();
    (0..count)
        .map(|_| {
            let (z1, z2, z3) = (normal(), normal(), normal());
            [l11 * z1, l21 * z1 + l22 * z2, 0.4 * z3]
        })
        .collect()
}

fn cmax_of(eta: &[f64; 3]) -> (f64, f64) {
    let cl = CL * math::exp(eta[0]);
    let v = V * math::exp(eta[1]);
    let ka = KA * math::exp(eta[2]);
    let k = cl / v;
    let tmax = math::ln(ka / k) / (ka - k);
    let c = |t: f64| DOSE * ka / (v * (ka - k)) * (math::exp(-k * t) - math::exp(-ka * t));
    (c(tmax), tmax)
}

#[test]
fn population_summaries_are_per_draw_metric_distributions_not_a_metric_of_the_mean_curve() {
    let draws = 1500;
    let report = run(&population_request(draws, 20260928));
    assert_eq!(report.results.len(), 2 * draws);
    assert!(report.failures.is_empty());
    let cmax = summary(&report, "subject-1", "cmax");
    assert_eq!(
        (cmax.requested, cmax.evaluated, cmax.failed, cmax.summarised),
        (draws, draws, 0, draws)
    );

    // Independent population: closed-form Cmax over 40 000 separately generated etas.
    let etas = independent_etas(40_000, 7);
    let mut reference: Vec<f64> = etas.iter().map(|e| cmax_of(e).0).collect();
    reference.sort_by(f64::total_cmp);
    let reference_median = reference[reference.len() / 2];
    let reference_mean = reference.iter().sum::<f64>() / reference.len() as f64;
    let sd = (reference
        .iter()
        .map(|v| (v - reference_mean).powi(2))
        .sum::<f64>()
        / reference.len() as f64)
        .sqrt();
    let median = cmax.quantiles.iter().find(|q| q.0 == 0.5).unwrap().1;
    let standard_error = 1.25 * sd / (draws as f64).sqrt();
    assert!(
        (median - reference_median).abs() < 4.0 * standard_error,
        "median Cmax {median} vs independent {reference_median} (4 SE = {})",
        4.0 * standard_error
    );
    assert!((cmax.mean.unwrap() - reference_mean).abs() < 4.0 * sd / (draws as f64).sqrt());

    // The negative control: Cmax of the *mean* concentration curve is a different, smaller number
    // than the mean of per-draw Cmax, because a maximum does not commute with averaging.
    let mean_curve_cmax = (1..=2400)
        .map(|i| {
            let t = i as f64 * 0.01;
            etas.iter()
                .take(4000)
                .map(|e| {
                    let (cl, v, ka) = (
                        CL * math::exp(e[0]),
                        V * math::exp(e[1]),
                        KA * math::exp(e[2]),
                    );
                    let k = cl / v;
                    DOSE * ka / (v * (ka - k)) * (math::exp(-k * t) - math::exp(-ka * t))
                })
                .sum::<f64>()
                / 4000.0
        })
        .fold(f64::MIN, f64::max);
    assert!(
        reference_mean > mean_curve_cmax + 0.05,
        "mean of per-draw Cmax {reference_mean} vs Cmax of mean curve {mean_curve_cmax}"
    );
    assert!(cmax.mean.unwrap() > mean_curve_cmax + 0.02);
}

#[test]
fn population_draws_are_reproducible_seed_dependent_and_thread_invariant() {
    let (model, population, hash) = fixture();
    let request = population_request(40, 11);
    let policy = |threads| RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    let one = compute_derived_metrics(&model, &population, &request, &policy(1), &hash).unwrap();
    let again = compute_derived_metrics(&model, &population, &request, &policy(1), &hash).unwrap();
    let four = compute_derived_metrics(&model, &population, &request, &policy(4), &hash).unwrap();
    assert_eq!(one.results, again.results);
    assert_eq!(one.results, four.results);
    assert_eq!(one.population_summaries, four.population_summaries);
    let other_seed = compute_derived_metrics(
        &model,
        &population,
        &population_request(40, 12),
        &policy(1),
        &hash,
    )
    .unwrap();
    assert_ne!(one.results, other_seed.results);
    let rng = one.provenance.rng.as_ref().unwrap();
    assert_eq!(rng.algorithm, "ChaCha8");
    assert_eq!(one.provenance.rng_seed, Some(11));
    assert_eq!(
        one.provenance.quantile_method.as_deref(),
        Some("linear_interpolation_type_7")
    );
}

fn draw_models(base: &ExecutableModelPlan, omegas: &[f64]) -> Vec<ParameterDraw> {
    omegas
        .iter()
        .enumerate()
        .map(|(source_draw, &omega)| {
            let mut matrix = vec![vec![0.0; 3]; 3];
            for (i, row) in matrix.iter_mut().enumerate() {
                row[i] = omega;
            }
            ParameterDraw {
                source_draw,
                model: base.with_omega(&matrix).map_err(|e| e.to_string()),
            }
        })
        .collect()
}

#[test]
fn a_parameter_draw_is_shared_across_subjects_while_latent_draws_are_subject_specific() {
    let (model, population, hash) = fixture();
    // Two subjects with the identical scenario: any difference between them within a parameter
    // draw can only come from their own latent draws.
    let mut twin = population.clone();
    twin.subjects[1] = mantra_data::SubjectEvents {
        subject: mantra_types::SubjectId("twin".into()),
        events: twin.subjects[0]
            .events
            .iter()
            .cloned()
            .map(|mut record| {
                record.subject = mantra_types::SubjectId("twin".into());
                record
            })
            .collect(),
    };
    // Draw 0 has (numerically) negligible variability, draw 1 a large one.
    let draws = ParameterDraws {
        draws: draw_models(&model, &[1e-10, 0.5]),
        source: BTreeMap::from([("provider".into(), "test".into())]),
    };
    let mut request = request(vec![("auc", MetricKind::Integral)], 24.0);
    request.population = PopulationSpec::ParameterUncertainty {
        variability_draws: 3,
        quantiles: vec![0.5],
        seed: Some(5),
    };
    let report = compute_derived_metrics_with_parameter_draws(
        &draws,
        &twin,
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    assert_eq!(report.results.len(), 2 * 2 * 3);
    let auc = |parameter: usize, subject: &str, variability: usize| {
        report
            .results
            .iter()
            .find(|r| {
                r.subject.0 == subject
                    && r.parameter_draw == Some(parameter)
                    && r.variability_draw == Some(variability)
            })
            .unwrap()
            .metrics[0]
            .value
            .unwrap()
    };
    for variability in 0..3 {
        // Shared parameter draw with no variability: identical scenario, identical result.
        assert!((auc(0, "subject-1", variability) - auc(0, "twin", variability)).abs() < 1e-3);
        // Large variability: the subjects' own latent streams differ.
        assert!((auc(1, "subject-1", variability) - auc(1, "twin", variability)).abs() > 1e-2);
    }
    let provenance = report.provenance.parameter_uncertainty.as_ref().unwrap();
    assert_eq!(
        (
            provenance.parameter_draws,
            provenance.parameter_draws_failed
        ),
        (2, 0)
    );
    assert_eq!(provenance.source["provider"], "test");
    let s = summary(&report, "subject-1", "auc");
    assert_eq!(
        (s.requested, s.evaluated, s.failed, s.summarised),
        (6, 6, 0, 6)
    );
}

#[test]
fn a_failed_parameter_draw_stays_in_every_denominator() {
    let (model, population, hash) = fixture();
    let mut draws = draw_models(&model, &[0.1, 0.1, 0.1]);
    draws[1].model = Err("upstream draw 1 did not converge".into());
    let mut request = request(vec![("auc", MetricKind::Integral)], 24.0);
    request.population = PopulationSpec::ParameterUncertainty {
        variability_draws: 4,
        quantiles: vec![0.5],
        seed: Some(9),
    };
    let policy = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    let report = compute_derived_metrics_with_parameter_draws(
        &ParameterDraws {
            draws: draws.clone(),
            source: BTreeMap::new(),
        },
        &population,
        &request,
        &policy,
        &hash,
    )
    .unwrap();
    let subjects = population.subjects.len();
    assert_eq!(report.failures.len(), subjects * 4);
    assert!(report.failures.iter().all(|f| f.parameter_draw == Some(1)));
    assert!(report.failures[0].message.contains("did not converge"));
    let s = summary(&report, "subject-1", "auc");
    assert_eq!(
        (s.requested, s.evaluated, s.failed, s.summarised),
        (12, 8, 4, 8)
    );
    assert_eq!(
        report
            .provenance
            .parameter_uncertainty
            .as_ref()
            .unwrap()
            .parameter_draws_failed,
        1
    );
    // Without capture the failure is an error, never a silent drop.
    let error = compute_derived_metrics_with_parameter_draws(
        &ParameterDraws {
            draws,
            source: BTreeMap::new(),
        },
        &population,
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("capture-failures"), "{error}");
}

#[test]
fn quantile_probabilities_default_and_status_counts_split_typed_outcomes() {
    let mut request = request(
        vec![(
            "never",
            MetricKind::FirstCrossing {
                threshold: 500.0,
                direction: CrossingDirection::Either,
            },
        )],
        24.0,
    );
    request.population = PopulationSpec::Population {
        draws: 6,
        quantiles: vec![],
        seed: Some(2),
    };
    let report = run(&request);
    let s = summary(&report, "subject-1", "never");
    assert_eq!(s.status_counts["no_crossing"], 6);
    assert_eq!((s.summarised, s.evaluated), (0, 6));
    assert!(s.quantiles.is_empty() && s.mean.is_none());
    let mut with_values = population_request(50, 3);
    with_values.population = PopulationSpec::Population {
        draws: 50,
        quantiles: vec![],
        seed: Some(3),
    };
    let report = run(&with_values);
    let probabilities: Vec<f64> = summary(&report, "subject-1", "auc")
        .quantiles
        .iter()
        .map(|q| q.0)
        .collect();
    assert_eq!(probabilities, vec![0.05, 0.25, 0.5, 0.75, 0.95]);
}

// ---------------------------------------------------------------------------------------------
// Stage 3: periodic regimens and steady-state certification
// ---------------------------------------------------------------------------------------------

use mantra_engine::derived_metrics::{
    BurnInPolicy, PeriodicRegimen, RegimenAction, SteadyStateEvidence,
};

/// A subject with no dosing of its own (a regimen replaces the scenario's doses): one
/// observation record, which a metrics request ignores.
fn bare_population() -> mantra_data::SegmentedPopulation {
    mantra_data::compile_events(&[mantra_data::EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        subject: mantra_types::SubjectId("s".into()),
        time: 1.0,
        order: None,
        source_row: 0,
        endpoint: None,
        event: mantra_data::EventKind::Observation { value: 1.0 },
    }])
    .unwrap()
}

fn compile(path_model: &[u8]) -> (ExecutableModelPlan, String) {
    let package = load_model_package(path_model).unwrap().package;
    let hash = package.semantic_hash().unwrap();
    (package.compile().unwrap(), hash)
}

fn iv_dose(offset: f64, amount: f64) -> RegimenAction {
    RegimenAction::Dose {
        offset,
        order: None,
        administration: mantra_data::DoseAdministration::Iv,
        amount: Some(amount),
        rate: None,
        duration: None,
        lag: None,
        bioavailability: None,
    }
}

fn steady_request(burn_in: BurnInPolicy, tau: f64, endpoint: &str) -> DerivedMetricRequest {
    DerivedMetricRequest {
        frem_experiment: None,
        series: Vec::new(),
        summary: None,
        schema_version: DERIVED_METRIC_REQUEST_SCHEMA.into(),
        target: EndpointTarget {
            endpoint: SemanticId(endpoint.into()),
            scale: None,
        }
        .into(),
        trajectory: TrajectorySpec::ContinuousPrediction {
            window: Window {
                start: 0.0,
                end: tau,
            },
            event_side: Some(EventSide::After),
            end_event_side: Some(EventSide::Before),
        },
        metrics: vec![
            MetricSpec {
                series: None,
                id: "auc_tau".into(),
                kind: MetricKind::Integral,
            },
            MetricSpec {
                series: None,
                id: "cmax_ss".into(),
                kind: MetricKind::Maximum,
            },
            MetricSpec {
                series: None,
                id: "cmin_ss".into(),
                kind: MetricKind::Minimum,
            },
            MetricSpec {
                series: None,
                id: "tmax_ss".into(),
                kind: MetricKind::TimeOfMaximum {
                    tie: TiePolicy::First,
                },
            },
            MetricSpec {
                series: None,
                id: "trough".into(),
                kind: MetricKind::ValueAtTime {
                    time: tau,
                    event_side: Some(EventSide::Before),
                },
            },
        ],
        population: PopulationSpec::Typical,
        numerics: NumericsPolicy::default(),
        regimen: Some(PeriodicRegimen {
            cycle: vec![iv_dose(0.0, 100.0)],
            period: tau,
            burn_in,
        }),
    }
}

fn convergence(atol: f64, rtol: f64, consecutive: usize, maximum: usize) -> BurnInPolicy {
    BurnInPolicy::PeriodicConvergence {
        absolute_tolerance: atol,
        relative_tolerance: rtol,
        consecutive_cycles: consecutive,
        maximum_cycles: maximum,
    }
}

fn evidence(report: &DerivedMetricReport) -> &SteadyStateEvidence {
    report.results[0].steady_state.as_ref().unwrap()
}

#[test]
fn repeated_iv_bolus_steady_state_matches_dose_over_clearance_and_the_geometric_series() {
    let (model, hash) = compile(include_bytes!(
        "../../../fixtures/one_compartment_iv_initial_state.model.json"
    ));
    let tau = 12.0;
    let request = steady_request(convergence(1e-10, 1e-10, 2, 400), tau, "DV");
    let report = compute_derived_metrics(
        &model,
        &bare_population(),
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    let ss = evidence(&report);
    assert_eq!(ss.policy, "periodic_convergence");
    assert!(ss.converged);
    let criterion = ss.criterion.as_ref().unwrap();
    assert_eq!(criterion.state_components, vec!["central".to_string()]);
    assert!(criterion.final_residual <= 1.0);
    assert_eq!(criterion.residual_history.len(), criterion.cycles_attempted);
    assert!(
        criterion.residual_history[0] > 1.0,
        "the first boundary is far from steady state"
    );

    let k = CL / V;
    let cmax = DOSE / V / (1.0 - math::exp(-k * tau));
    let cmin = cmax * math::exp(-k * tau);
    let m = |id: &str| metric(&report, 0, id);
    assert!(
        (m("auc_tau").value.unwrap() - DOSE / CL).abs() < 1e-7,
        "AUC_tau = dose / CL"
    );
    assert!((m("cmax_ss").value.unwrap() - cmax).abs() < 1e-8);
    assert!((m("cmin_ss").value.unwrap() - cmin).abs() < 1e-8);
    assert!((m("trough").value.unwrap() - cmin).abs() < 1e-8);
    // Times are relative to the start of the analysed cycle: the peak is at the dose.
    assert_eq!(m("tmax_ss").time, Some(0.0));
    assert_eq!(m("auc_tau").status, MetricStatus::Ok);
    assert!((ss.analysed_cycle_start - (ss.cycles_simulated - 1) as f64 * tau).abs() < 1e-9);
}

#[test]
fn non_convergence_is_a_typed_status_not_a_silently_returned_answer() {
    let (model, hash) = compile(include_bytes!(
        "../../../fixtures/one_compartment_iv_initial_state.model.json"
    ));
    let request = steady_request(convergence(1e-12, 1e-12, 2, 3), 1.0, "DV");
    let report = compute_derived_metrics(
        &model,
        &bare_population(),
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    let ss = evidence(&report);
    assert!(!ss.converged);
    assert_eq!(ss.criterion.as_ref().unwrap().cycles_attempted, 3);
    let auc = metric(&report, 0, "auc_tau");
    assert_eq!(auc.status, MetricStatus::NotConverged);
    assert_eq!(
        auc.certificate.termination_reason,
        "steady_state_not_reached"
    );
    assert!(auc.value.is_some(), "the value stays available, labelled");
}

#[test]
fn fixed_cycles_is_a_finite_simulation_and_never_called_converged() {
    let (model, hash) = compile(include_bytes!(
        "../../../fixtures/one_compartment_iv_initial_state.model.json"
    ));
    let tau = 6.0;
    let cycles = 5;
    let request = steady_request(BurnInPolicy::FixedCycles { count: cycles }, tau, "DV");
    let report = compute_derived_metrics(
        &model,
        &bare_population(),
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    let ss = evidence(&report);
    assert_eq!(
        (ss.policy.as_str(), ss.converged, ss.cycles_simulated),
        ("fixed_cycles", false, cycles)
    );
    assert!(ss.criterion.is_none());
    // Superposition of the five doses over the last cycle, plus the fixture's 60 mg initial
    // amount decaying alongside (the declared baseline).
    let k = CL / V;
    let accumulation: f64 = (0..cycles).map(|j| math::exp(-k * j as f64 * tau)).sum();
    let from_doses = DOSE / V / k * (1.0 - math::exp(-k * tau)) * accumulation;
    let baseline =
        60.0 / V / k * math::exp(-k * (cycles - 1) as f64 * tau) * (1.0 - math::exp(-k * tau));
    assert!((metric(&report, 0, "auc_tau").value.unwrap() - (from_doses + baseline)).abs() < 1e-7);
    assert_eq!(metric(&report, 0, "auc_tau").status, MetricStatus::Ok);
}

#[test]
fn convergence_watches_hidden_compartments_not_just_the_endpoint() {
    // Two-compartment IV bolus, endpoint = the central amount. AUC_tau over the central amount
    // equals dose * (1/(k10)) only once the *peripheral* amount has also reached its periodic
    // state, so a premature "converged" verdict would show up as a wrong AUC.
    let (model, hash) = compile(include_bytes!(
        "../../../fixtures/two_compartment_matrix_exponential.model.json"
    ));
    let tau = 8.0;
    let request = steady_request(convergence(1e-9, 1e-9, 2, 500), tau, "DV");
    let report = compute_derived_metrics(
        &model,
        &bare_population(),
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    let ss = evidence(&report);
    assert!(ss.converged);
    let criterion = ss.criterion.as_ref().unwrap();
    assert_eq!(
        criterion.state_components,
        vec!["Central".to_string(), "Peripheral".to_string()]
    );
    // Integral of the central *amount* over a steady cycle is dose / k10 (k10 = CL/V1 = 0.2).
    assert!((metric(&report, 0, "auc_tau").value.unwrap() - DOSE / 0.2).abs() < 1e-5);
    assert!(
        criterion.cycles_attempted > 8,
        "the slow peripheral phase needs many cycles"
    );
}

#[test]
fn a_kernel_without_a_complete_finite_state_refuses_convergence_but_allows_fixed_cycles() {
    let (model, hash) = compile(include_bytes!(
        "../../../fixtures/one_compartment_transit_fixed_n.model.json"
    ));
    let oral = |burn_in| {
        let mut request = steady_request(burn_in, 12.0, "DV");
        request.regimen.as_mut().unwrap().cycle = vec![RegimenAction::Dose {
            offset: 0.0,
            order: None,
            administration: mantra_data::DoseAdministration::Extravascular,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
        }];
        request
    };
    let error = compute_derived_metrics(
        &model,
        &bare_population(),
        &oral(convergence(1e-8, 1e-8, 2, 50)),
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("complete component state"), "{error}");
    let report = compute_derived_metrics(
        &model,
        &bare_population(),
        &oral(BurnInPolicy::FixedCycles { count: 4 }),
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    assert!(!evidence(&report).converged);
    assert_eq!(metric(&report, 0, "auc_tau").status, MetricStatus::Ok);
}

#[test]
fn non_periodic_drivers_and_double_dosing_are_rejected_explicitly() {
    // A time-varying series covariate is not periodic.
    let package = load_model_package(include_bytes!(
        "../../../validation/covariates_time_varying/fixtures/oracle_one_compartment_linear.model.json"
    ))
    .unwrap()
    .package;
    let hash = package.semantic_hash().unwrap();
    let document = mantra_data::load_event_document(include_bytes!(
        "../../../validation/covariates_time_varying/fixtures/oracle_series.events.json"
    ))
    .unwrap()
    .document;
    let population = compile_event_document(&document).unwrap();
    let model = mantra_engine::covariates::bind_series_backed_covariates(
        package.compile().unwrap(),
        &population.declarations,
    )
    .unwrap();
    let request = steady_request(convergence(1e-8, 1e-8, 2, 50), 12.0, "DV");
    let error = compute_derived_metrics(
        &model,
        &population,
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("periodic driver"), "{error}");

    // A regimen replaces the scenario's dosing: an event document that also doses is refused.
    let (model, population, hash) = fixture();
    let mut oral = steady_request(BurnInPolicy::FixedCycles { count: 2 }, 12.0, "DV");
    oral.regimen.as_mut().unwrap().cycle = vec![iv_dose(0.0, 100.0)];
    let error =
        compute_derived_metrics(&model, &population, &oral, &RuntimePolicy::default(), &hash)
            .unwrap_err()
            .to_string();
    assert!(error.contains("replaces the scenario's dosing"), "{error}");
}

#[test]
fn a_malformed_cycle_is_rejected_by_the_canonical_dose_rules() {
    let (model, hash) = compile(include_bytes!(
        "../../../fixtures/one_compartment_iv_initial_state.model.json"
    ));
    let mut request = steady_request(BurnInPolicy::FixedCycles { count: 2 }, 12.0, "DV");
    request.regimen.as_mut().unwrap().cycle = vec![iv_dose(12.0, 100.0)];
    let error = compute_derived_metrics(
        &model,
        &bare_population(),
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("offset"), "{error}");
    request.regimen.as_mut().unwrap().cycle = vec![iv_dose(0.0, -5.0)];
    assert!(compute_derived_metrics(
        &model,
        &bare_population(),
        &request,
        &RuntimePolicy::default(),
        &hash
    )
    .is_err());
}

#[test]
fn a_regimen_composes_with_the_population_layer() {
    let (model, hash) = compile(include_bytes!(
        "../../../fixtures/one_compartment_iv_initial_state.model.json"
    ));
    let mut request = steady_request(convergence(1e-9, 1e-9, 2, 400), 12.0, "DV");
    request.population = PopulationSpec::Population {
        draws: 30,
        quantiles: vec![0.5],
        seed: Some(4),
    };
    let report = compute_derived_metrics(
        &model,
        &bare_population(),
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    assert_eq!(report.results.len(), 30);
    assert!(report
        .results
        .iter()
        .all(|r| r.steady_state.as_ref().unwrap().converged));
    // Each draw has its own CL, and AUC_tau = dose / CL_i differs between draws.
    let aucs: Vec<f64> = report
        .results
        .iter()
        .map(|r| r.metrics[0].value.unwrap())
        .collect();
    assert!(aucs.iter().any(|a| (a - aucs[0]).abs() > 1e-3));
    assert_eq!(report.population_summaries[0].summarised, 30);
}

// ---- observed_outcome (residual unexplained variability) ----------------------------------------

const SCHEDULE: [f64; 7] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];

fn observed_request(noise_draws: usize, seed: u64) -> DerivedMetricRequest {
    let mut request = request(
        vec![("auc", MetricKind::Integral), ("cmax", MetricKind::Maximum)],
        24.0,
    );
    request.trajectory = TrajectorySpec::ObservedOutcome {
        times: SCHEDULE.to_vec(),
        interpolation: SampleInterpolation::LinearTrapezoid,
        event_side: Some(EventSide::After),
        noise_draws,
        censoring: None,
        seed: Some(seed),
    };
    request
}

fn observed_values(report: &DerivedMetricReport, id: &str) -> Vec<f64> {
    report
        .results
        .iter()
        .filter(|r| r.subject.0 == report.results[0].subject.0)
        .map(|r| {
            r.metrics
                .iter()
                .find(|m| m.id == id)
                .unwrap()
                .value
                .unwrap()
        })
        .collect()
}

fn mean_sd(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, variance.sqrt())
}

#[test]
fn observed_auc_matches_the_analytic_noise_moments_and_cmax_is_biased_upward() {
    let n = 4000;
    let report = run(&observed_request(n, 11));
    let auc = observed_values(&report, "auc");
    assert_eq!(auc.len(), n);
    let (mean, sd) = mean_sd(&auc);
    // Independent closed form: the trapezoid AUC is linear in the samples, so with
    // combined_normal variance sigma_add^2 + sigma_prop^2 * pred^2 its mean is the noise-free
    // trapezoid and its variance sum(w_i^2 * var_i).
    let mut weights = [0.0; 7];
    for i in 0..6 {
        let dt = SCHEDULE[i + 1] - SCHEDULE[i];
        weights[i] += 0.5 * dt;
        weights[i + 1] += 0.5 * dt;
    }
    let truth: f64 = (0..6)
        .map(|i| {
            0.5 * (conc(SCHEDULE[i]) + conc(SCHEDULE[i + 1])) * (SCHEDULE[i + 1] - SCHEDULE[i])
        })
        .sum();
    let variance: f64 = SCHEDULE
        .iter()
        .zip(weights)
        .map(|(&t, w)| w * w * (0.05f64.powi(2) + 0.1f64.powi(2) * conc(t).powi(2)))
        .sum();
    let standard_error = sd / (n as f64).sqrt();
    assert!(
        (mean - truth).abs() < 5.0 * standard_error,
        "{mean} vs {truth}"
    );
    assert!(
        (sd / variance.sqrt() - 1.0).abs() < 0.05,
        "{sd} vs {}",
        variance.sqrt()
    );
    // The observed sample extremum is not the latent one: the maximum of noisy samples is biased
    // upward relative to the noise-free sample maximum.
    let latent_cmax = SCHEDULE.iter().map(|&t| conc(t)).fold(f64::MIN, f64::max);
    let (cmax_mean, _) = mean_sd(&observed_values(&report, "cmax"));
    assert!(
        cmax_mean > latent_cmax + 0.005,
        "{cmax_mean} vs {latent_cmax}"
    );
    // Denominators and provenance state the noise axis.
    let summary = &report.population_summaries[0];
    assert_eq!(
        (summary.requested, summary.evaluated, summary.summarised),
        (n, n, n)
    );
    assert!(report
        .provenance
        .rng
        .as_ref()
        .unwrap()
        .observation_noise_purpose
        .is_some());
}

#[test]
fn observed_noise_is_keyed_seed_dependent_and_thread_invariant() {
    let (model, population, hash) = fixture();
    let go = |request: &DerivedMetricRequest, threads| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        compute_derived_metrics(&model, &population, request, &policy, &hash).unwrap()
    };
    let base = go(&observed_request(3, 5), 1);
    let wide = go(&observed_request(3, 5), 4);
    assert_eq!(base.results, wide.results);
    // Draw 0 of a larger request is the same stream as draw 0 of a smaller one.
    let more = go(&observed_request(5, 5), 1);
    assert_eq!(base.results[0].metrics, more.results[0].metrics);
    assert_ne!(
        base.results[0].metrics,
        go(&observed_request(3, 6), 1).results[0].metrics
    );
}

#[test]
fn observed_outcome_needs_a_seed_and_rejects_regimens_and_bad_limits() {
    let (model, population, hash) = fixture();
    let attempt = |request: &DerivedMetricRequest| {
        compute_derived_metrics(
            &model,
            &population,
            request,
            &RuntimePolicy::default(),
            &hash,
        )
    };
    let mut unseeded = observed_request(2, 1);
    if let TrajectorySpec::ObservedOutcome { seed, .. } = &mut unseeded.trajectory {
        *seed = None;
    }
    assert!(attempt(&unseeded).unwrap_err().to_string().contains("seed"));
    let mut zero = observed_request(0, 1);
    assert!(attempt(&zero).is_err());
    zero = observed_request(2, 1);
    if let TrajectorySpec::ObservedOutcome { censoring, .. } = &mut zero.trajectory {
        *censoring = Some(mantra_engine::derived_metrics::ObservationCensoring {
            lloq: Some(2.0),
            uloq: Some(1.0),
            policy: mantra_engine::derived_metrics::CensoringPolicy::KeepValue,
        });
    }
    assert!(attempt(&zero).is_err());
}

#[test]
fn censoring_policies_are_distinct_counted_and_never_silent() {
    use mantra_engine::derived_metrics::{CensoringPolicy, ObservationCensoring};
    let n = 200;
    let with = |policy| {
        let mut request = observed_request(n, 3);
        request.metrics.push(MetricSpec {
            series: None,
            id: "tmax".into(),
            kind: MetricKind::TimeOfMaximum {
                tie: TiePolicy::First,
            },
        });
        if let TrajectorySpec::ObservedOutcome { censoring, .. } = &mut request.trajectory {
            // The 24 h concentration is ~0.05 with SD ~0.05, so an LLOQ of 0.06 censors that
            // sample in roughly 60% of realisations and no other.
            *censoring = Some(ObservationCensoring {
                lloq: Some(0.06),
                uloq: None,
                policy,
            });
        }
        run(&request)
    };
    let keep = with(CensoringPolicy::KeepValue);
    let fail = with(CensoringPolicy::FailRealisation);
    let drop = with(CensoringPolicy::DropFlagged);
    let baseline = run(&observed_request(n, 3));
    // Keep: identical values to the uncensored run (same stream), with the count reported.
    assert_eq!(
        observed_values(&keep, "auc"),
        observed_values(&baseline, "auc")
    );
    // Results are ordered subject by subject; the first `n` are subject-1's.
    let censored_keep = keep
        .results
        .iter()
        .take(n)
        .filter(|r| r.metrics[0].certificate.censored_samples.unwrap() >= 1)
        .count();
    assert!(
        censored_keep > n / 4 && censored_keep < n * 9 / 10,
        "{censored_keep}"
    );
    // Fail: exactly the realisations `keep` counted as censored take the typed status with no
    // value; the rest are ordinary; every one stays in the denominators.
    for (kept, failed) in keep.results.iter().zip(&fail.results).take(n) {
        let counted = kept.metrics[0].certificate.censored_samples.unwrap() >= 1;
        for metric in &failed.metrics {
            assert_eq!(metric.status == MetricStatus::CensoredRealisation, counted);
            assert_eq!(metric.value.is_none(), counted);
        }
    }
    let summary = &fail.population_summaries[0];
    assert_eq!((summary.requested, summary.evaluated), (n, n));
    assert_eq!(summary.status_counts["censored_realisation"], censored_keep);
    assert_eq!(summary.summarised, n - censored_keep);
    // Drop: fewer samples enter the trapezoid, so the AUC differs from the kept one.
    let (kept_mean, _) = mean_sd(&observed_values(&keep, "auc"));
    let (dropped_mean, _) = mean_sd(&observed_values(&drop, "auc"));
    assert!(
        (kept_mean - dropped_mean).abs() > 0.5,
        "{kept_mean} vs {dropped_mean}"
    );
}

#[test]
fn linear_up_log_down_sampled_schedule_matches_the_closed_form_and_rejects_crossings() {
    let mut request = request(vec![("auc", MetricKind::Integral)], 24.0);
    request.trajectory = TrajectorySpec::SampledPrediction {
        times: SCHEDULE.to_vec(),
        interpolation: SampleInterpolation::LinearUpLogDown,
        event_side: Some(EventSide::After),
    };
    let report = run(&request);
    let expected: f64 = (0..6)
        .map(|i| {
            let (y1, y2) = (conc(SCHEDULE[i]), conc(SCHEDULE[i + 1]));
            let dt = SCHEDULE[i + 1] - SCHEDULE[i];
            if y1 > y2 {
                (y1 - y2) * dt / math::ln(y1 / y2)
            } else {
                0.5 * (y1 + y2) * dt
            }
        })
        .sum();
    let got = metric(&report, 0, "auc").value.unwrap();
    assert!(
        (got - expected).abs() < 1e-9 * expected.abs(),
        "{got} vs {expected}"
    );
    request.metrics.push(MetricSpec {
        series: None,
        id: "t".into(),
        kind: MetricKind::DurationAbove {
            threshold: 1.0,
            boundary: BoundaryConvention::Strict,
        },
    });
    let (model, population, hash) = fixture();
    assert!(compute_derived_metrics(
        &model,
        &population,
        &request,
        &RuntimePolicy::default(),
        &hash
    )
    .is_err());
}

// ---------------------------------------------------------------------------------------------
// Stage 4: diffsol output integration (`ode_output_integral`) against the common probe path
// ---------------------------------------------------------------------------------------------

const MM_VMAX: f64 = 40.0;
const MM_KM: f64 = 80.0;

/// Amount left after `t` hours of Michaelis-Menten elimination from `a0`, from the implicit
/// first integral `Km ln(a0/A) + (a0 - A) = Vmax t`, solved by bisection (independent of any ODE
/// solver and of the Lambert-W form the validation oracle uses).
fn mm_amount(a0: f64, t: f64) -> f64 {
    let residual = |a: f64| MM_KM * math::ln(a0 / a) + (a0 - a) - MM_VMAX * t;
    let (mut lo, mut hi) = (1e-300_f64, a0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if residual(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Exact `integral of A dt` over `t` hours from `a0`: `dt = -(Km + A) dA / (Vmax A)`, so
/// `A dt = -(Km + A) dA / Vmax`.
fn mm_auc(a0: f64, t: f64) -> f64 {
    let a = mm_amount(a0, t);
    (MM_KM * (a0 - a) + 0.5 * (a0 * a0 - a * a)) / MM_VMAX
}

fn mm_setup(
    doses: &[(f64, f64)],
) -> (
    ExecutableModelPlan,
    mantra_data::SegmentedPopulation,
    String,
) {
    let package = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_michaelis_menten.model.json"
    ))
    .unwrap()
    .package;
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let records: Vec<String> = doses
        .iter()
        .enumerate()
        .map(|(row, (time, amount))| {
            format!(
                r#"{{"subject":"s1","time":{time},"order":0,"source_row":{row},"kind":"bolus_dose","amount":{amount}}}"#
            )
        })
        .collect();
    let document = format!(
        r#"{{"schema_version":"mantra.events/v1alpha3","units":{{"time":"h","amount":"mg","concentration":"mg/L"}},"records":[{}]}}"#,
        records.join(",")
    );
    let document = mantra_data::load_event_document(document.as_bytes())
        .unwrap()
        .document;
    (model, compile_event_document(&document).unwrap(), hash)
}

fn mm_request(
    start: f64,
    end: f64,
    event_side: Option<EventSide>,
    method: IntegrationMethod,
    metrics: Vec<(&str, MetricKind)>,
) -> DerivedMetricRequest {
    let mut request = request(metrics, end);
    request.trajectory = TrajectorySpec::ContinuousPrediction {
        window: Window { start, end },
        event_side,
        end_event_side: None,
    };
    request.numerics.integration_method = method;
    request
}

fn mm_metric(
    doses: &[(f64, f64)],
    request: &DerivedMetricRequest,
    policy: &RuntimePolicy,
) -> Result<DerivedMetricReport, mantra_types::MantraError> {
    let (model, population, hash) = mm_setup(doses);
    compute_derived_metrics(&model, &population, request, policy, &hash)
}

fn auc_of(report: &DerivedMetricReport, id: &str) -> (f64, String) {
    let m = metric(report, 0, id);
    assert_eq!(m.status, MetricStatus::Ok);
    (m.value.unwrap(), m.certificate.termination_reason.clone())
}

#[test]
fn ode_output_integral_matches_the_michaelis_menten_closed_form_across_a_second_dose() {
    let doses = [(0.0, 100.0), (6.0, 60.0)];
    let metrics = || vec![("auc", MetricKind::Integral)];
    let policy = RuntimePolicy::default();
    // Window [0, 12] starts on the first dose; the second bolus at t=6 is a state jump inside it.
    let a_before_second = mm_amount(100.0, 6.0);
    let exact = mm_auc(100.0, 6.0) + mm_auc(a_before_second + 60.0, 6.0);
    let without_second_dose = mm_auc(100.0, 12.0);
    assert!(
        exact - without_second_dose > 10.0,
        "the reference must be sensitive to the second dose"
    );

    let output = mm_metric(
        &doses,
        &mm_request(
            0.0,
            12.0,
            Some(EventSide::After),
            IntegrationMethod::OdeOutputIntegral,
            metrics(),
        ),
        &policy,
    )
    .unwrap();
    let probe = mm_metric(
        &doses,
        &mm_request(
            0.0,
            12.0,
            Some(EventSide::After),
            IntegrationMethod::AdaptiveProbe,
            metrics(),
        ),
        &policy,
    )
    .unwrap();
    let (output_value, output_reason) = auc_of(&output, "auc");
    let (probe_value, probe_reason) = auc_of(&probe, "auc");
    assert_eq!(output_reason, "ode_output_integral");
    assert_ne!(probe_reason, "ode_output_integral");
    assert!(
        (output_value - exact).abs() < 1e-6 * exact,
        "output integral {output_value} vs closed form {exact}"
    );
    assert!(
        (output_value - probe_value).abs() < 1e-5 * exact,
        "output integral {output_value} vs adaptive probe {probe_value}"
    );
    // Two solver segments (before / after the second dose) contributed.
    assert_eq!(metric(&output, 0, "auc").certificate.evaluations, 2);
}

/// Issue #420: an endpoint that observes a declared output, a nonlinear function of the state, is
/// integrated by diffsol's output integration of the output itself. The output here is the
/// Michaelis-Menten elimination rate `Vmax A / (Km + A)`, whose integral over a stretch with no dose
/// is exactly the amount eliminated, `A(start) - A(end)`.
#[test]
fn ode_output_integral_integrates_a_declared_output() {
    let mut package: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_michaelis_menten.model.json"
    ))
    .unwrap();
    let model = &mut package["scientific_model"];
    model["parameters"][2]["unit"] = serde_json::json!({"symbol": "mg/h"});
    model["interface"] = serde_json::json!({"outputs": [{
        "id": "ELIMINATION", "unit": {"symbol": "mg/h"},
        "expression": {"op": "divide",
            "numerator": {"op": "multiply", "args": [
                {"op": "individual", "id": "Vmax_i"}, {"op": "state", "id": "Central"}]},
            "denominator": {"op": "add", "args": [
                {"op": "individual", "id": "Km_i"}, {"op": "state", "id": "Central"}]}}}]});
    model["endpoints"][0]["prediction"] = serde_json::json!({"output": {"id": "ELIMINATION"}});
    let package = load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package;
    let hash = package.semantic_hash().unwrap();
    let plan = package.compile().unwrap();
    let (_, population, _) = mm_setup(&[(0.0, 100.0), (6.0, 60.0)]);
    let before_second = mm_amount(100.0, 6.0);
    let at_end = mm_amount(before_second + 60.0, 6.0);
    let exact = (100.0 - before_second) + (before_second + 60.0 - at_end);
    let metrics = || vec![("auc", MetricKind::Integral)];
    let at = |method| {
        compute_derived_metrics(
            &plan,
            &population,
            &mm_request(0.0, 12.0, Some(EventSide::After), method, metrics()),
            &RuntimePolicy::default(),
            &hash,
        )
        .unwrap()
    };
    let (output, reason) = auc_of(&at(IntegrationMethod::OdeOutputIntegral), "auc");
    let (probe, _) = auc_of(&at(IntegrationMethod::AdaptiveProbe), "auc");
    assert_eq!(reason, "ode_output_integral");
    assert!(
        (output - exact).abs() < 1e-6 * exact,
        "output integral {output} vs the amount eliminated {exact}"
    );
    assert!(
        (output - probe).abs() < 1e-5 * exact,
        "output integral {output} vs adaptive probe {probe}"
    );
}

#[test]
fn ode_output_integral_over_an_interior_window_and_time_weighted_average() {
    let doses = [(0.0, 100.0), (6.0, 60.0)];
    let policy = RuntimePolicy::default();
    let (start, end) = (2.0, 9.0);
    let a_start = mm_amount(100.0, start);
    let a_before_second = mm_amount(100.0, 6.0);
    let exact = mm_auc(a_start, 6.0 - start) + mm_auc(a_before_second + 60.0, end - 6.0);
    let report = mm_metric(
        &doses,
        &mm_request(
            start,
            end,
            None,
            IntegrationMethod::OdeOutputIntegral,
            vec![
                ("auc", MetricKind::Integral),
                ("twa", MetricKind::TimeWeightedAverage),
            ],
        ),
        &policy,
    )
    .unwrap();
    let (auc, _) = auc_of(&report, "auc");
    let (twa, _) = auc_of(&report, "twa");
    assert!((auc - exact).abs() < 1e-6 * exact, "{auc} vs {exact}");
    assert!((twa - exact / (end - start)).abs() < 1e-6 * exact / (end - start));
}

#[test]
fn ode_output_integral_honours_the_declared_scale_and_a_tighter_tolerance_moves_toward_the_truth() {
    let doses = [(0.0, 100.0)];
    let policy = RuntimePolicy::default();
    let exact = mm_auc(100.0, 12.0);
    let mut scaled = mm_request(
        0.0,
        12.0,
        Some(EventSide::After),
        IntegrationMethod::OdeOutputIntegral,
        vec![("auc", MetricKind::Integral)],
    );
    set_scale(
        &mut scaled.target,
        Scale {
            factor: 1000.0,
            output_unit: "ug".into(),
        },
    );
    let (value, _) = auc_of(&mm_metric(&doses, &scaled, &policy).unwrap(), "auc");
    assert!((value - 1000.0 * exact).abs() < 1e-6 * 1000.0 * exact);

    // A loose output tolerance is honoured by diffsol (looser error, still in its budget), and the
    // default is at least as accurate as the loose setting.
    let error_at = |absolute: f64, relative: f64| {
        let mut request = mm_request(
            0.0,
            12.0,
            Some(EventSide::After),
            IntegrationMethod::OdeOutputIntegral,
            vec![("auc", MetricKind::Integral)],
        );
        request.numerics.absolute_tolerance = absolute;
        request.numerics.relative_tolerance = relative;
        let (value, _) = auc_of(&mm_metric(&doses, &request, &policy).unwrap(), "auc");
        (value - exact).abs()
    };
    let loose = error_at(1e-2, 1e-2);
    let tight = error_at(1e-10, 1e-10);
    assert!(tight <= loose + 1e-12, "tight {tight} vs loose {loose}");
    assert!(tight < 1e-7 * exact, "tight error {tight}");
}

#[test]
fn ode_output_integral_is_explicitly_unsupported_where_it_has_no_meaning() {
    // An analytical kernel has no ODE to integrate.
    let (model, population, hash) = fixture();
    let mut analytic = request(vec![("auc", MetricKind::Integral)], 24.0);
    analytic.numerics.integration_method = IntegrationMethod::OdeOutputIntegral;
    let error = compute_derived_metrics(
        &model,
        &population,
        &analytic,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap_err();
    assert!(
        matches!(error, mantra_types::MantraError::Unsupported(_)),
        "{error:?}"
    );

    let doses = [(0.0, 100.0)];
    let policy = RuntimePolicy::default();
    // A sampled trajectory has no continuous trajectory to integrate.
    let mut sampled = mm_request(
        0.0,
        12.0,
        Some(EventSide::After),
        IntegrationMethod::OdeOutputIntegral,
        vec![("auc", MetricKind::Integral)],
    );
    sampled.trajectory = TrajectorySpec::SampledPrediction {
        times: vec![0.0, 4.0, 12.0],
        interpolation: SampleInterpolation::LinearTrapezoid,
        event_side: Some(EventSide::After),
    };
    assert!(matches!(
        mm_metric(&doses, &sampled, &policy).unwrap_err(),
        mantra_types::MantraError::Unsupported(_)
    ));

    // A request the method cannot affect is rejected rather than silently ignoring the setting.
    let extrema_only = mm_request(
        0.0,
        12.0,
        Some(EventSide::After),
        IntegrationMethod::OdeOutputIntegral,
        vec![("cmax", MetricKind::Maximum)],
    );
    assert!(matches!(
        mm_metric(&doses, &extrema_only, &policy).unwrap_err(),
        mantra_types::MantraError::Validation(_)
    ));

    // MANTRA's own Rodas4 stepper has no output integration; refuse rather than fall back.
    let rodas = RuntimePolicy {
        generic_ode_solver: mantra_model::GenericOdeSolverPolicy {
            value_only: mantra_model::GenericOdeSolverMethod::Rodas4,
            ..Default::default()
        },
        ..RuntimePolicy::default()
    };
    let integral = mm_request(
        0.0,
        12.0,
        Some(EventSide::After),
        IntegrationMethod::OdeOutputIntegral,
        vec![("auc", MetricKind::Integral)],
    );
    assert!(matches!(
        mm_metric(&doses, &integral, &rodas).unwrap_err(),
        mantra_types::MantraError::Unsupported(_)
    ));
}

#[test]
fn ode_output_integral_works_with_every_diffsol_backed_solver() {
    let doses = [(0.0, 100.0), (6.0, 60.0)];
    let exact = mm_auc(100.0, 6.0) + mm_auc(mm_amount(100.0, 6.0) + 60.0, 6.0);
    for method in [
        mantra_model::GenericOdeSolverMethod::Bdf,
        mantra_model::GenericOdeSolverMethod::Esdirk34,
        mantra_model::GenericOdeSolverMethod::Tsit45,
    ] {
        let policy = RuntimePolicy {
            generic_ode_solver: mantra_model::GenericOdeSolverPolicy {
                value_only: method,
                ..Default::default()
            },
            ..RuntimePolicy::default()
        };
        let report = mm_metric(
            &doses,
            &mm_request(
                0.0,
                12.0,
                Some(EventSide::After),
                IntegrationMethod::OdeOutputIntegral,
                vec![("auc", MetricKind::Integral)],
            ),
            &policy,
        )
        .unwrap();
        let (value, _) = auc_of(&report, "auc");
        assert!(
            (value - exact).abs() < 1e-5 * exact,
            "{method:?}: {value} vs {exact}"
        );
    }
}
