//! Requests are refused by name before any work: the directional profile's direction and grid, the
//! local-sensitivity request's schema, parameters, scales and derived-metric target, and the
//! surface engine's axes and extra starts. Each case edits a request that is accepted, and the
//! derived-metric evaluand is run end to end against the closed-form AUC `D / CL`.

use mantra_data::{compile_event_document, load_event_document};
use mantra_explore::*;
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::json;

const DOSE: f64 = 100.0;
const CL: f64 = 4.2;

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/../../validation/explore/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn plan_and_population() -> (
    mantra_model::ExecutableModelPlan,
    mantra_data::SegmentedPopulation,
) {
    let package = load_model_package(&fixture("simple.model.json"))
        .unwrap()
        .package;
    let plan = package.compile().unwrap();
    let document = mantra_data::load_event_document(&fixture("simple.events.json"))
        .unwrap()
        .document;
    (plan, compile_event_document(&document).unwrap())
}

// ---------------------------------------------------------------- directional profile request

fn directional() -> DirectionalProfileRequest {
    DirectionalProfileRequest {
        schema_version: DIRECTIONAL_PROFILE_REQUEST_SCHEMA.into(),
        direction: vec![
            DirectionComponent {
                target: CoordinateTarget::parameter("x"),
                component: 1.0,
            },
            DirectionComponent {
                target: CoordinateTarget::parameter("y"),
                component: -1.0,
            },
        ],
        half_range: 1.0,
        points_per_side: 2,
        profile: ProfilePolicy::default(),
        marginal_approximation: Default::default(),
    }
}

#[test]
fn a_directional_request_is_refused_by_name_for_each_defect() {
    directional()
        .validate()
        .expect("the base request validates");
    let refused = |edit: &dyn Fn(&mut DirectionalProfileRequest)| {
        let mut r = directional();
        edit(&mut r);
        r.validate().expect_err("refused")
    };
    assert!(
        refused(&|r| r.schema_version = "v0".into()).contains("unsupported schema_version \"v0\"")
    );
    assert_eq!(
        refused(&|r| r.direction.clear()),
        "a directional profile needs a non-empty direction"
    );
    assert_eq!(
        refused(&|r| r.direction[1].component = f64::NAN),
        "direction component y is not finite"
    );
    assert_eq!(
        refused(&|r| r.direction[1].target = CoordinateTarget::parameter("x")),
        "direction names coordinate x twice"
    );
    for half_range in [0.0, -1.0, f64::INFINITY] {
        assert_eq!(
            refused(&|r| r.half_range = half_range),
            "half_range must be positive and finite"
        );
    }
    assert_eq!(
        refused(&|r| r.points_per_side = 0),
        "points_per_side must be positive"
    );
    assert!(refused(&|r| r.profile.extra_starts = vec![ProfileStart {
        label: "a".into(),
        values: vec![],
    }])
    .contains("cannot honour chart-coordinate bounds or extra starts"));
}

// ---------------------------------------------------------------- local-sensitivity request

fn sensitivity() -> serde_json::Value {
    json!({
        "schema_version": "mantra.local-sensitivity-request/v1alpha1",
        "anchor": {"kind": "model"},
        "target": {"kind": "derived_metrics", "finite_difference_step": 1e-4, "request": {
            "schema_version": "mantra.derived-metric-request/v1alpha1",
            "target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction",
                           "window": {"start": 0.0, "end": 200.0}, "event_side": "after"},
            "metrics": [{"id": "auc", "kind": "integral"}],
            "population": {"kind": "typical"}}},
        "parameters": ["CL", "V"],
        "definition": {"kind": "scaled", "scales": {"CL": 2.0, "V": 1.0}},
        "chart": "model_chart",
    })
}

fn sensitivity_refusal(edit: impl Fn(&mut serde_json::Value)) -> String {
    let mut value = sensitivity();
    edit(&mut value);
    let request: SensitivityRequest = serde_json::from_value(value).unwrap();
    request.validate().expect_err("refused")
}

#[test]
fn a_local_sensitivity_request_is_refused_by_name_for_each_defect() {
    let request: SensitivityRequest = serde_json::from_value(sensitivity()).unwrap();
    request.validate().expect("the base request validates");
    assert!(sensitivity_refusal(|r| r["schema_version"] = json!("v0"))
        .contains("unsupported local-sensitivity request schema_version `v0`"));
    assert_eq!(
        sensitivity_refusal(|r| r["parameters"] = json!([])),
        "`parameters`, when given, must name at least one parameter"
    );
    assert_eq!(
        sensitivity_refusal(|r| r["definition"]["scales"]["V"] = json!(0.0)),
        "scale for `V` must be finite and positive"
    );
    assert!(sensitivity_refusal(|r| {
        r["target"]["request"]["population"] = json!({"kind": "population", "draws": 10})
    })
    .contains("defined for `population: typical` only"));
    assert!(sensitivity_refusal(|r| {
        r["target"]["request"]["metrics"] = json!([
            {"id": "auc", "kind": "integral"},
            {"id": "n", "kind": "crossing_count", "threshold": 3.0, "direction": "either"}])
    })
    .starts_with("metric n is not a real-valued metric"));
    for step in [0.0, -1e-4] {
        assert_eq!(
            sensitivity_refusal(|r| r["target"]["finite_difference_step"] = json!(step)),
            "`finite_difference_step` must be finite and positive"
        );
    }
}

#[test]
fn a_parameter_listed_twice_is_refused_at_resolution() {
    let (plan, population) = plan_and_population();
    let mut value = sensitivity();
    value["parameters"] = json!(["CL", "V", "CL"]);
    let request: SensitivityRequest = serde_json::from_value(value).unwrap();
    let error = run_sensitivity(
        &plan,
        &population,
        &request,
        &RuntimePolicy::default(),
        lineage(),
        "model",
    )
    .unwrap_err();
    assert_eq!(error, "parameter `CL` is listed twice");
}

// ---------------------------------------------------------------- surface engine

fn quad(c: &[f64]) -> Result<f64, String> {
    Ok(c.iter().map(|x| x * x).sum())
}

fn surface(request: &ExplorationRequest) -> Result<Exploration, String> {
    let natural = |c: &[f64]| Ok(c.to_vec());
    let ctx = SurfaceContext {
        anchor_kind: "model".into(),
        coordinates: ["x", "y", "z"].map(ChartCoordinate::unmodelled).to_vec(),
        natural_parameter_names: vec!["x".into(), "y".into(), "z".into()],
        anchor: vec![0.0; 3],
        plan: None,
        evaluand_description: "analytic quadratic".into(),
        gradient_objective: None,
        objective_name: None,
        random_effect_treatment: "none".into(),
        objective: &quad,
        blocks: None,
        natural: &natural,
        gradient: None,
        metric: None,
        metric_description: String::new(),
    };
    explore_surface(request, &ctx, lineage())
}

fn axis(coordinate: &str) -> AxisSpec {
    AxisSpec {
        target: CoordinateTarget::parameter(coordinate),
        range: Some(CoordinateRange::chart(-1.0, 1.0)),
    }
}

fn exploration(axes: Vec<AxisSpec>, nuisance: NuisanceTreatment) -> ExplorationRequest {
    ExplorationRequest {
        schema_version: SURFACE_EXPLORATION_REQUEST_SCHEMA.into(),
        marginal_approximation: Default::default(),
        anchor: AnchorSpec::Model,
        axes,
        nuisance_treatment: nuisance,
        evaluands: vec![EvaluandSpec {
            id: "nll".into(),
            kind: EvaluandKind::LaplaceContinuousObservedNll,
            metric: None,
            derived_metric: None,
            supplied: None,
        }],
        design: DesignSpec::TensorGrid {
            points_per_axis: 3,
            max_candidates: 1000,
            frame: None,
        },
        summaries: vec![],
    }
}

fn profiled(profile: ProfilePolicy) -> NuisanceTreatment {
    NuisanceTreatment::Profiled { profile }
}

#[test]
fn the_surface_engine_refuses_repeated_axes_and_malformed_starts() {
    // Accepted: one axis, profiled with the defaults.
    let out = surface(&exploration(
        vec![axis("x")],
        profiled(ProfilePolicy::default()),
    ))
    .unwrap();
    assert_eq!(out.points.len(), 3);
    for p in &out.points {
        let x = p.axis_values[0];
        assert!((p.value.unwrap() - x * x).abs() < 1e-10);
    }

    assert_eq!(
        surface(&exploration(
            vec![axis("x"), axis("x")],
            NuisanceTreatment::HeldAtAnchor
        ))
        .unwrap_err(),
        "axes must name distinct coordinates"
    );
    for tolerance in [-1.0, f64::NAN] {
        assert_eq!(
            surface(&exploration(
                vec![axis("x")],
                profiled(ProfilePolicy {
                    start_agreement_tolerance: tolerance,
                    ..ProfilePolicy::default()
                })
            ))
            .unwrap_err(),
            "start_agreement_tolerance must be finite and non-negative"
        );
    }
    let start = |values: Vec<(&str, f64)>| ProfileStart {
        label: "s".into(),
        values: values
            .into_iter()
            .map(|(c, v)| NuisanceValue {
                target: CoordinateTarget::parameter(c),
                value: ScaledValue::Chart(v),
            })
            .collect(),
    };
    for values in [vec![("y", 1.0), ("y", 2.0)], vec![("z", f64::INFINITY)]] {
        let coordinate = values[0].0;
        let error = surface(&exploration(
            vec![axis("x")],
            profiled(ProfilePolicy {
                extra_starts: vec![start(values)],
                ..ProfilePolicy::default()
            }),
        ))
        .unwrap_err();
        assert!(
            error.starts_with("start \"s\": ")
                && error.contains(coordinate)
                && (error.contains("is repeated") || error.contains("not a finite coordinate")),
            "{error}"
        );
    }
}

// ---------------------------------------------------------------- derived-metric evaluand

fn auc_request(metric: &str, points: usize) -> ExplorationRequest {
    let mut value: serde_json::Value =
        serde_json::from_slice(&fixture("evaluand_auc.request.json")).unwrap();
    value["design"]["points_per_axis"] = json!(points);
    value["evaluands"][0]["derived_metric"]["metric"] = json!(metric);
    value["evaluands"][0]["derived_metric"]["request"]["metrics"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "never", "kind": "first_crossing",
                     "threshold": 1.0e6, "direction": "rising"}));
    serde_json::from_value(value).unwrap()
}

#[test]
fn a_derived_metric_evaluand_is_the_closed_form_auc_at_every_point() {
    let (plan, population) = plan_and_population();
    let out = run_exploration(
        &plan,
        &population,
        &auc_request("auc", 3),
        &RuntimePolicy::default(),
        lineage(),
    )
    .unwrap();
    assert_eq!(out.points.len(), 3);
    for p in &out.points {
        // The axis is log CL offset from the anchor: AUC = D / CL at each point, independently.
        let cl = mantra_types::math::exp(p.axis_values[0]);
        assert!((cl / CL - 1.0).abs() < 0.5, "axis is the log of CL: {cl}");
        let want = DOSE / cl;
        let got = p.value.expect("every point evaluates");
        assert!((got - want).abs() < 1e-4 * want, "{got} vs {want}");
    }
    let description = serde_json::to_string(&out.report).unwrap();
    assert!(description.contains("#64 derived metric"), "{description}");

    // A metric with no value (a crossing that never happens) is an evaluation_failed row, never a
    // number, and stays in the denominator.
    let out = run_exploration(
        &plan,
        &population,
        &auc_request("never", 2),
        &RuntimePolicy::default(),
        lineage(),
    )
    .unwrap();
    assert_eq!(out.points.len(), 2);
    for p in &out.points {
        assert_eq!(p.status, PointStatus::EvaluationFailed);
        assert!(p.value.is_none());
        let failure = p.failure.as_deref().unwrap();
        assert!(
            failure.starts_with("derived metric status ")
                && failure.ends_with(": no value is reported"),
            "{failure}"
        );
    }
    assert_eq!(out.report.denominators.failed, 2);
}

// ---------------------------------------------------------------- supplied objective (#329)

fn supplied(likelihood_scale: bool) -> EvaluandSpec {
    EvaluandSpec {
        id: "nll".into(),
        kind: EvaluandKind::SuppliedObjective,
        metric: None,
        derived_metric: None,
        supplied: Some(SuppliedObjective {
            name: "SomeCost".into(),
            likelihood_scale,
        }),
    }
}

#[test]
fn a_supplied_objective_is_profiled_and_kept_off_what_it_cannot_support() {
    let mut request = exploration(vec![axis("x")], profiled(ProfilePolicy::default()));
    request.evaluands = vec![supplied(true)];
    request.summaries = vec![SummarySpec::ProfileConfidenceSet {
        evaluand: "nll".into(),
        level: 0.95,
    }];
    let out = surface(&request).unwrap();
    assert_eq!(out.report.evaluands[0].kind, "supplied_objective");
    assert_eq!(out.points.len(), 3);

    // Off a likelihood scale, no Wilks set; never a gradient or metric summary.
    request.evaluands = vec![supplied(false)];
    let error = request.validate().unwrap_err();
    assert!(
        error.contains("SomeCost is not on a likelihood scale"),
        "{error}"
    );
    request.summaries = vec![SummarySpec::GradientActivity {
        evaluand: "nll".into(),
    }];
    let error = request.validate().unwrap_err();
    assert!(error.contains("gradient or metric"), "{error}");

    // Unnamed, or a name on another kind.
    request.summaries.clear();
    request.evaluands[0].supplied = None;
    assert!(request.validate().unwrap_err().contains("needs `supplied`"));
    request.evaluands = vec![EvaluandSpec {
        supplied: supplied(true).supplied,
        ..EvaluandSpec::laplace_nll("nll")
    }];
    let error = request.validate().unwrap_err();
    assert!(
        error.contains("supplied_objective or supplied_quantity evaluand only"),
        "{error}"
    );

    // `mantra explore`'s own surface has no closure for it.
    request.evaluands = vec![supplied(true)];
    let (plan, population) = plan_and_population();
    let error = run_exploration(
        &plan,
        &population,
        &request,
        &RuntimePolicy::default(),
        lineage(),
    )
    .err()
    .unwrap();
    assert!(error.contains("builds no surface for it"), "{error}");
}

// ---------------------------------------------------------------- no random effect (#410)

/// A plan with no random effect has one objective, `FixedEffectsLikelihood` (issue #389): its
/// surface is never called `LaplaceContinuous`, whichever approximation the request names, and
/// its values are that likelihood's.
#[test]
fn a_plan_with_no_random_effect_is_explored_under_fixed_effects_likelihood() {
    let read = |name: &str| {
        std::fs::read(format!(
            "{}/../../validation/model_discrimination/fixtures/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    };
    let mut document: serde_json::Value =
        serde_json::from_slice(&read("linear_a.model.json")).unwrap();
    let model = &mut document["scientific_model"];
    model["random_effects"] = json!([]);
    model["individual_parameters"][0]["expression"] = json!({"op": "fixed", "id": "THETA"});
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population = compile_event_document(
        &load_event_document(&read("linear.events.json"))
            .unwrap()
            .document,
    )
    .unwrap();
    let theta = plan.chart_coordinates(&plan.theta_blocks())[0].clone();
    let request = ExplorationRequest {
        axes: vec![AxisSpec {
            target: theta.target.clone(),
            range: Some(CoordinateRange::chart_offset(-0.1, 0.1)),
        }],
        ..exploration(vec![], NuisanceTreatment::HeldAtAnchor)
    };
    let explored = run_exploration(
        &plan,
        &population,
        &request,
        &RuntimePolicy::default(),
        lineage(),
    )
    .unwrap();
    let text = serde_json::to_string(&explored.report).unwrap();
    assert!(text.contains("FixedEffectsLikelihood"), "{text}");
    // So is its point stream's header (`--points`), where `marginal_approximation` alone said
    // `laplace_continuous`.
    assert_eq!(
        explored.header.objective_name.as_deref(),
        Some("FixedEffectsLikelihood")
    );
    assert!(!text.contains("LaplaceContinuous"), "{text}");
    assert!(!text.contains("conditional eta modes"), "{text}");
    let anchor = explored.report.anchor.value.unwrap();
    let direct = mantra_engine::evaluate_population(&plan, &population, &RuntimePolicy::default())
        .unwrap()
        .objective
        .unwrap();
    assert_eq!(anchor.to_bits(), direct.to_bits());
}

#[test]
fn mantra_explore_builds_no_surface_for_a_supplied_quantity() {
    let mut request = exploration(vec![axis("x")], NuisanceTreatment::HeldAtAnchor);
    request.evaluands = vec![EvaluandSpec {
        id: "q".into(),
        kind: EvaluandKind::SuppliedQuantity,
        metric: None,
        derived_metric: None,
        supplied: Some(SuppliedObjective {
            name: "ProtocolOutput".into(),
            likelihood_scale: false,
        }),
    }];
    request.validate().unwrap();
    let (plan, population) = plan_and_population();
    let error = run_exploration(
        &plan,
        &population,
        &request,
        &RuntimePolicy::default(),
        lineage(),
    )
    .err()
    .unwrap();
    assert_eq!(
        error,
        "the supplied quantity ProtocolOutput is scored by its caller's own surface \
         (`explore_surface`); `mantra explore` builds no surface for it"
    );
}
