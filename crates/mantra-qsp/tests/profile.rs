//! Profiles and local rank of a QSP calibration (issue #329, `docs/qsp.md` "Searching, profiles
//! and local rank"): the declared objective scored through the explorer under its own name, a
//! Wilks interval read only on a likelihood scale, and a product the data cannot separate shown
//! as an open profile and a null direction of the named operator.

use mantra_explore::{
    AnchorSpec, AxisRange, AxisSpec, DesignSpec, EvaluandKind, EvaluandSpec, ExplorationRequest,
    Lineage, NuisanceTreatment, ProfilePolicy, SummaryResult, SummarySpec, SuppliedObjective,
    SURFACE_EXPLORATION_REQUEST_SCHEMA,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::fit::fit;
use mantra_qsp::profile::{profile, ProfileAnchor};
use mantra_qsp::request::VarianceMeaning;
use mantra_qsp::{QspCalibrationRequest, QspMeasurements, QspProtocol};

const EXAMPLE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/models/qsp-ligand-receptor-signal"
);

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{EXAMPLE}/{name}")).unwrap()
}

fn package() -> ModelPackage {
    load_model_package(&read("model.json")).unwrap().package
}

/// The demonstrator with the activation rate multiplied by a second positive parameter, `SCALE`:
/// the data see only the product `KACT * SCALE`.
fn product_package() -> ModelPackage {
    let mut document: serde_json::Value = serde_json::from_slice(&read("model.json")).unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "domain": "positive", "id": "SCALE", "role": "structural",
            "unit": {"symbol": "1"}, "value": 1.0
        }));
    let kact = model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|p| p["id"] == "KACT_i")
        .unwrap();
    let expression = kact["expression"].take();
    kact["expression"] = serde_json::json!({
        "op": "multiply", "args": [{"op": "fixed", "id": "SCALE"}, expression]
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
}

fn protocol() -> QspProtocol {
    serde_json::from_slice(&read("protocol.json")).unwrap()
}

fn measurements() -> QspMeasurements {
    serde_json::from_slice(&read("measurements.json")).unwrap()
}

fn request(file: &str) -> QspCalibrationRequest {
    serde_json::from_slice(&read(file)).unwrap()
}

/// `request` with every listed parameter held at the package's value too, so that a profile
/// re-fits few coordinates at each point.
fn holding(file: &str, ids: &[&str]) -> QspCalibrationRequest {
    let mut document: serde_json::Value = serde_json::from_slice(&read(file)).unwrap();
    let held = document["held"]["held"].as_array_mut().unwrap();
    for id in ids {
        held.push(serde_json::json!({"kind": "parameter", "id": id}));
    }
    serde_json::from_value(document).unwrap()
}

/// The rate constants a quick profile holds: the receptor's turnover and the signal's, at the
/// values the measurements were generated from. Held at the package's values instead, the fit
/// drives `KOFF` to where the likelihood is flat in it, and the local rank names that null.
const HELD: [(&str, f64); 6] = [
    ("KINT", 0.15),
    ("KSYN", 0.2),
    ("KDEG", 0.1),
    ("KACT", 1.5),
    ("KS", 0.25),
    ("FI", 0.7),
];

/// The package with the held rate constants at the generating values.
fn generating_package() -> ModelPackage {
    let mut package = package();
    for parameter in &mut package.scientific_model.parameters {
        if let Some((_, value)) = HELD.iter().find(|(id, _)| *id == parameter.id.0) {
            parameter.value = *value;
        }
    }
    package
}

fn known_variance() -> QspCalibrationRequest {
    let mut request = holding(
        "request-wrc.json",
        &["KON", "KOFF", "KINT", "KSYN", "KDEG", "KS", "FI"],
    );
    let mantra_qsp::request::ObjectiveDeclaration::WeightedResidualCost {
        variance_meaning, ..
    } = &mut request.objective
    else {
        unreachable!()
    };
    *variance_meaning = VarianceMeaning::KnownInverseVariance;
    request
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(2),
        ..RuntimePolicy::default()
    }
}

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

/// A one-axis profile of `coordinate`, `half_width` chart units either way of the fit, every
/// other coordinate re-optimized, with a 95% Wilks set where `wilks`.
fn exploration(
    coordinate: &str,
    half_width: f64,
    points: usize,
    wilks: bool,
) -> ExplorationRequest {
    ExplorationRequest {
        schema_version: SURFACE_EXPLORATION_REQUEST_SCHEMA.into(),
        marginal_approximation: Default::default(),
        anchor: AnchorSpec::FitReport,
        axes: vec![AxisSpec {
            coordinate: coordinate.into(),
            range: Some(AxisRange::ChartOffsetFromAnchor {
                min: -half_width,
                max: half_width,
            }),
        }],
        nuisance_treatment: NuisanceTreatment::Profiled {
            profile: ProfilePolicy::default(),
        },
        evaluands: vec![EvaluandSpec {
            id: "objective".into(),
            kind: EvaluandKind::SuppliedObjective,
            metric: None,
            derived_metric: None,
            supplied: None,
        }],
        design: DesignSpec::TensorGrid {
            points_per_axis: points,
            max_candidates: 1000,
            frame: None,
        },
        summaries: if wilks {
            vec![SummarySpec::ProfileConfidenceSet {
                evaluand: "objective".into(),
                level: 0.95,
            }]
        } else {
            Vec::new()
        },
    }
}

fn confidence_set(result: &mantra_qsp::profile::QspProfileResult) -> (Option<f64>, Option<f64>) {
    result
        .exploration
        .summaries
        .iter()
        .find_map(|summary| match summary {
            SummaryResult::ProfileConfidenceSet {
                lower_crossing,
                upper_crossing,
                ..
            } => Some((*lower_crossing, *upper_crossing)),
            _ => None,
        })
        .expect("a confidence set")
}

/// The likelihood objective's profile is of `DeterministicMechanisticLikelihood`, by that name,
/// with a closed Wilks interval about the estimate; its observed Hessian has full local rank.
#[test]
fn the_likelihood_profile_is_named_and_reads_a_wilks_interval() {
    let held: Vec<&str> = HELD.iter().map(|(id, _)| *id).collect();
    let (package, request) = (generating_package(), holding("request.json", &held));
    let fitted = fit(&package, &protocol(), &measurements(), &request, &policy()).unwrap();
    let profiled = profile(
        &package,
        &protocol(),
        &measurements(),
        &request,
        Some(&fitted),
        &exploration("log_KON", 0.3, 7, true),
        &policy(),
        lineage(),
    )
    .unwrap();
    // The point stream's header names the objective its points score, never the request's
    // default approximation alone.
    let header = serde_json::to_string(&profiled.exploration.header).unwrap();
    assert_eq!(
        profiled.exploration.header.objective_name.as_deref(),
        Some("DeterministicMechanisticLikelihood"),
        "{header}"
    );
    // The residual SDs are on the surface and re-optimized at every point, as the fit estimates
    // them: at the range's ends they are not the fit's. Held at the fit, every rise would be
    // overstated and the interval narrowed.
    let names = &profiled.exploration.report.natural_parameter_names;
    for sd in ["PROP_C", "PROP_S"] {
        let at = names
            .iter()
            .position(|n| n == sd)
            .expect("the SD on the surface");
        let fitted_sd = fitted
            .estimates
            .iter()
            .find(|e| e.parameter == sd)
            .unwrap()
            .value;
        for point in [
            profiled.exploration.points.first(),
            profiled.exploration.points.last(),
        ] {
            let values = point.unwrap().natural_values.as_ref().unwrap();
            assert!(
                (values[at] - fitted_sd).abs() > 1e-6 * fitted_sd,
                "{sd}: {} at the end, {fitted_sd} at the fit",
                values[at]
            );
        }
    }
    let profiled = profiled.result;
    assert_eq!(profiled.anchor, ProfileAnchor::Fit);
    assert!(profiled.likelihood_scale);
    let text = serde_json::to_string(&profiled).unwrap();
    assert!(text.contains("DeterministicMechanisticLikelihood"));
    assert!(!text.contains("LaplaceContinuous"), "{text}");
    assert_eq!(profiled.exploration.evaluands[0].kind, "supplied_objective");
    let (lower, upper) = confidence_set(&profiled);
    let estimate = mantra_types::math::ln(
        fitted
            .estimates
            .iter()
            .find(|e| e.parameter == "KON")
            .unwrap()
            .value,
    );
    let (lower, upper) = (lower.unwrap(), upper.unwrap());
    assert!(
        lower < estimate && estimate < upper,
        "{lower} {estimate} {upper}"
    );
    let rank = &profiled.local_rank;
    assert!(rank.operator.contains("DeterministicMechanisticLikelihood"));
    assert_eq!(
        rank.spectrum.as_ref().unwrap().null_dimension,
        0,
        "{rank:?}"
    );
}

/// With `KACT * SCALE` all the data see, the cost's `J'WJ` has one null direction, along
/// `log_KACT - log_SCALE`, and the profile of `log_SCALE` is flat to the end of its range on both
/// sides: no interval, never a closed one.
#[test]
fn a_product_the_data_cannot_separate_is_a_null_direction_and_an_open_profile() {
    let (package, request) = (product_package(), known_variance());
    let fitted = fit(&package, &protocol(), &measurements(), &request, &policy()).unwrap();
    let profiled = profile(
        &package,
        &protocol(),
        &measurements(),
        &request,
        Some(&fitted),
        &exploration("log_SCALE", 1.0, 5, true),
        &policy(),
        lineage(),
    )
    .unwrap();
    let values: Vec<f64> = profiled
        .exploration
        .points
        .iter()
        .filter_map(|p| p.value)
        .collect();
    assert_eq!(values.len(), 5);
    let profiled = profiled.result;
    assert!(profiled.likelihood_scale);
    let rank = &profiled.local_rank;
    assert!(rank.operator.contains("J'WJ"), "{}", rank.operator);
    assert_eq!(
        rank.spectrum.as_ref().unwrap().null_dimension,
        1,
        "{rank:?}"
    );
    let [null] = rank.null_combinations.as_slice() else {
        panic!("{rank:?}")
    };
    let loading = |label: &str| {
        null.terms
            .iter()
            .find(|t| t.parameter == label)
            .map_or(0.0, |t| t.loading)
    };
    let (kact, scale) = (loading("log_KACT"), loading("log_SCALE"));
    // Loadings are scaled to a largest of one.
    assert!((kact.abs() - 1.0).abs() < 1e-3, "{null:?}");
    assert!((kact + scale).abs() < 1e-3, "{null:?}");
    assert_eq!(confidence_set(&profiled), (None, None));
    let spread = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - values.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(spread < 1e-3, "{values:?}");
}

/// A cost whose weights' meaning is relative is no likelihood: a Wilks set is refused by name.
#[test]
fn a_relative_cost_takes_no_wilks_set() {
    let (package, request) = (package(), request("request-wrc.json"));
    let fitted = fit(&package, &protocol(), &measurements(), &request, &policy()).unwrap();
    let error = profile(
        &package,
        &protocol(),
        &measurements(),
        &request,
        Some(&fitted),
        &exploration("log_KON", 0.5, 3, true),
        &policy(),
        lineage(),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("likelihood scale"), "{error}");
}

/// An evaluand that names another objective than the request's is refused, as is a fit anchor
/// for a profile anchored at the model.
#[test]
fn a_disagreeing_declaration_is_refused() {
    let (package, request) = (package(), request("request.json"));
    let mut named = exploration("log_KON", 0.5, 3, false);
    named.evaluands[0].supplied = Some(SuppliedObjective {
        name: "WeightedResidualCost".into(),
        likelihood_scale: true,
    });
    let error = profile(
        &package,
        &protocol(),
        &measurements(),
        &request,
        None,
        &named,
        &policy(),
        lineage(),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("calibration request's objective"), "{error}");
    let error = profile(
        &package,
        &protocol(),
        &measurements(),
        &request,
        None,
        &exploration("log_KON", 0.5, 3, false),
        &policy(),
        lineage(),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("no QSP fit was given"), "{error}");
}
