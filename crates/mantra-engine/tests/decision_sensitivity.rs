//! Issue #66 stage 3: exact decision sensitivities of derived metrics, checked against closed
//! forms written here independently of any production formula (one-compartment oral Bateman).

use mantra_data::compile_event_document;
use mantra_engine::derived_metrics::{
    compute_derived_metrics, CrossingDirection, DerivedMetricReport, DerivedMetricRequest,
    EndpointTarget, EventSide, MetricKind, MetricSpec, MetricStatus, NumericsPolicy,
    PopulationSpec, SensitivityStatus, TiePolicy, TrajectorySpec, Window,
    DERIVED_METRIC_REQUEST_SCHEMA,
};
use mantra_model::{load_model_package, DecisionSeedLayout, DoseSeedField, RuntimePolicy};
use mantra_types::math;
use mantra_types::SemanticId;
use std::collections::BTreeMap;

const DOSE: f64 = 100.0;
const CL: f64 = 4.0;
const V: f64 = 20.0;
const KA: f64 = 1.2;

fn k() -> f64 {
    CL / V
}

/// Concentration per unit dose at `t` after a dose given at time `lag`.
fn unit_conc(t: f64, lag: f64) -> f64 {
    let s = t - lag;
    if s <= 0.0 {
        return 0.0;
    }
    KA / (V * (KA - k())) * (math::exp(-k() * s) - math::exp(-KA * s))
}

fn unit_conc_rate(t: f64, lag: f64) -> f64 {
    let s = t - lag;
    KA / (V * (KA - k())) * (-k() * math::exp(-k() * s) + KA * math::exp(-KA * s))
}

fn unit_auc(t: f64) -> f64 {
    KA / (V * (KA - k())) * ((1.0 - math::exp(-k() * t)) / k() - (1.0 - math::exp(-KA * t)) / KA)
}

fn run(
    fields: Vec<((usize, DoseSeedField), Vec<f64>)>,
    dimension: usize,
    metrics: Vec<(&str, MetricKind)>,
    end: f64,
) -> DerivedMetricReport {
    let package = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package;
    let hash = package.semantic_hash().unwrap();
    let model = package
        .compile()
        .unwrap()
        .with_decision_seeds(DecisionSeedLayout {
            dimension,
            fields: fields.into_iter().collect::<BTreeMap<_, _>>(),
            regimen: None,
        });
    let document = mantra_data::load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap()
    .document;
    let request = DerivedMetricRequest {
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
    };
    compute_derived_metrics(
        &model,
        &compile_event_document(&document).unwrap(),
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap()
}

fn sens(report: &DerivedMetricReport, subject: usize, id: &str) -> Vec<f64> {
    let metric = report.results[subject]
        .metrics
        .iter()
        .find(|m| m.id == id)
        .unwrap();
    let s = metric.sensitivity.as_ref().expect("sensitivity present");
    assert_eq!(s.status, SensitivityStatus::Differentiable, "{s:?}");
    s.gradient.clone()
}

#[test]
fn amount_gradients_match_the_closed_form_dose_proportionality() {
    let report = run(
        vec![((0, DoseSeedField::Amount), vec![1.0])],
        1,
        vec![
            ("auc", MetricKind::Integral),
            ("cmax", MetricKind::Maximum),
            (
                "c6",
                MetricKind::ValueAtTime {
                    time: 6.0,
                    event_side: None,
                },
            ),
            (
                "cross",
                MetricKind::FirstCrossing {
                    threshold: 2.0,
                    direction: CrossingDirection::Rising,
                },
            ),
        ],
        24.0,
    );
    let metric = &report.results[0].metrics[0];
    assert_eq!(metric.status, MetricStatus::Ok);
    // dAUC/dD = unit AUC; the value itself is unchanged by seeding.
    assert!((metric.value.unwrap() - DOSE * unit_auc(24.0)).abs() < 1e-6);
    let g = sens(&report, 0, "auc");
    assert!((g[0] - unit_auc(24.0)).abs() < 1e-7, "{g:?}");
    let tmax = math::ln(KA / k()) / (KA - k());
    let g = sens(&report, 0, "cmax");
    assert!((g[0] - unit_conc(tmax, 0.0)).abs() < 1e-8, "{g:?}");
    let g = sens(&report, 0, "c6");
    assert!((g[0] - unit_conc(6.0, 0.0)).abs() < 1e-10, "{g:?}");
    // Rising crossing t_c of D*c(t) = 2: dt_c/dD = -c/(D c').
    let t_c = report.results[0]
        .metrics
        .iter()
        .find(|m| m.id == "cross")
        .unwrap()
        .time
        .unwrap();
    let g = sens(&report, 0, "cross");
    let expected = -unit_conc(t_c, 0.0) / (DOSE * unit_conc_rate(t_c, 0.0));
    assert!(
        (g[0] - expected).abs() < 1e-6 * expected.abs(),
        "{g:?} {expected}"
    );
    // Subject 2 (source row 7) is unseeded: its gradient is exactly zero.
    let g = sens(&report, 1, "auc");
    assert_eq!(g, vec![0.0]);
}

#[test]
fn a_wrong_sign_or_scale_would_fail_the_lag_gradient() {
    // Lag of 0.5 h recorded on subject-1's dose would be needed; instead seed the nominal time
    // (dose moves later by 1 per unit decision): dC/dt0 = -D c'(t - t0).
    let report = run(
        vec![((0, DoseSeedField::Time), vec![1.0])],
        1,
        vec![
            (
                "c6",
                MetricKind::ValueAtTime {
                    time: 6.0,
                    event_side: None,
                },
            ),
            ("auc", MetricKind::Integral),
        ],
        24.0,
    );
    let g = sens(&report, 0, "c6");
    let expected = -DOSE * unit_conc_rate(6.0, 0.0);
    assert!((g[0] - expected).abs() < 1e-8, "{g:?} vs {expected}");
    // AUC over a fixed window loses the part of the curve pushed past the window end:
    // d/dt0 [D * unit_auc(24 - t0)] = -D * unit_conc(24).
    let g = sens(&report, 0, "auc");
    let expected = -DOSE * unit_conc(24.0, 0.0);
    assert!((g[0] - expected).abs() < 1e-6, "{g:?} vs {expected}");
    let _ = TiePolicy::First;
}
