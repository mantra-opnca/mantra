//! Geometry report with profile-likelihood probes along the weak eigendirections (issue #47).
//!
//! `mantra-geometry` computes the spectrum and the straight and geodesic probes, but a profile
//! re-optimizes every other chart coordinate with the `mantra-explore` optimizer, and explore sits
//! above geometry in the dependency order (explore -> fit -> geometry). This function composes them:
//! it runs `analyze_geometry`, reads the weak eigendirections it selected, profiles each with
//! [`mantra_explore::run_directional_profile`], and attaches the result to the same report.
//!
//! The straight probe and the profile of one direction use the same chart radius, the same anchor
//! and the same scored objective, so their difference is the effect of re-optimizing the nuisance
//! coordinates and nothing else. A direction whose profile cannot run is kept as a probe with its
//! `error` and a `failed` status; it is never dropped from the report.

use mantra_data::SegmentedPopulation;
use mantra_explore::{
    run_directional_profile, DirectionComponent, DirectionalProfile, DirectionalProfileRequest,
    Lineage, PointStatus, ProfilePolicy, DIRECTIONAL_PROFILE_REQUEST_SCHEMA,
};
use mantra_geometry::profile_probes::{
    ProfileProbeDenominators, ProfileProbePoint, ProfileProbePointStatus, WeakDirectionProfileProbe,
};
use mantra_geometry::{
    analyze_geometry, objective_approximation, GeometryReport, GeometryRequest, NamedValue,
    WeakDirectionProbe,
};
use mantra_model::chart_coordinate::labels_of;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{Diagnostic, MantraError, Result, Status};

/// `analyze_geometry`, plus `request.profile_probes` when it is set. Without it this is exactly
/// `analyze_geometry`.
pub fn analyze_geometry_with_profile_probes(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GeometryRequest,
) -> Result<GeometryReport> {
    // The probe settings are validated here, not by the inner call, which never sees them.
    request.validate()?;
    let Some(probe_request) = request.profile_probes.clone() else {
        return analyze_geometry(package, population, policy, request);
    };
    let mut stripped = request.clone();
    stripped.profile_probes = None;
    let mut report = analyze_geometry(package, population, policy, &stripped)?;
    report.request = request.clone();
    if report.status == Status::Unsupported {
        // The geometry itself did not run; there are no eigendirections to profile.
        return Ok(report);
    }
    let plan = package.compile()?;
    let approximation = objective_approximation(request.information_kind);
    // The explore driver records lineage hashes in its own report, which is not surfaced here: the
    // geometry report carries its own provenance, so nothing is invented for these fields.
    let lineage = || Lineage {
        model_sha256: report.provenance.model_hash.clone(),
        events_sha256: String::new(),
        request_sha256: String::new(),
        runtime_policy_sha256: String::new(),
        engine_version: env!("CARGO_PKG_VERSION").to_string(),
    };
    let labels: Vec<String> = report.information.parameters.clone();
    // The report's coordinates by what each moves: one list, built from the plan.
    let coordinates = plan.chart_coordinates(&plan.theta_blocks());
    let own_chart = labels_of(&coordinates) == labels;
    let objective = report.provenance.objective.clone().unwrap_or_default();
    let mut probes = Vec::with_capacity(report.weak_direction_probes.len());
    for straight in &report.weak_direction_probes {
        let outcome = unit_direction(straight, &labels).and_then(|direction| {
            if !own_chart {
                return Err(MantraError::Validation(
                    "profile probes: the information operator's coordinates are not the plan's \
                     own chart, so its eigendirections cannot be profiled"
                        .to_string(),
                )
                .to_string());
            }
            run_directional_profile(
                &plan,
                population,
                &DirectionalProfileRequest {
                    schema_version: DIRECTIONAL_PROFILE_REQUEST_SCHEMA.into(),
                    direction: coordinates
                        .iter()
                        .zip(&direction)
                        .map(|(coordinate, component)| DirectionComponent {
                            target: coordinate.target.clone(),
                            component: *component,
                        })
                        .collect(),
                    half_range: straight.chart_radius,
                    points_per_side: probe_request.points_per_side,
                    profile: ProfilePolicy {
                        max_iterations: probe_request.max_iterations,
                        gradient_tolerance: probe_request.gradient_tolerance,
                        finite_difference_step: probe_request.finite_difference_step,
                        ..ProfilePolicy::default()
                    },
                    marginal_approximation: approximation,
                },
                policy,
                lineage(),
            )
            .map(|profile| (direction, profile))
        });
        probes.push(match outcome {
            Ok((direction, profile)) => {
                profile_probe(straight, &labels, &direction, &objective, profile)
            }
            Err(error) => failed_probe(straight, &labels, &objective, error),
        });
    }
    if probes.iter().any(|p| p.status == Status::Failed) {
        report.status = Status::Failed;
        report.diagnostics.push(Diagnostic {
            code: "profile_probe_failed".into(),
            status: Status::Failed,
            message: "one or more profile probes could not run; they remain in the report with \
                      their error"
                .into(),
            context: Default::default(),
        });
    } else if probes.iter().any(|p| p.status == Status::Warning) {
        if report.status == Status::Ok {
            report.status = Status::Warning;
        }
        report.diagnostics.push(Diagnostic {
            code: "profile_probe_points_incomplete".into(),
            status: Status::Warning,
            message: "some profile points did not converge, sit at a bound or failed to evaluate; \
                      every point remains in the report with its status"
                .into(),
            context: Default::default(),
        });
    }
    report.profile_probes = probes;
    Ok(report)
}

/// The unit eigenvector the straight probe moved along, recovered from its own plus-branch chart
/// delta (`sign * radius * u`), so the profile uses exactly the direction the straight probe did.
fn unit_direction(
    straight: &WeakDirectionProbe,
    labels: &[String],
) -> std::result::Result<Vec<f64>, String> {
    let plus = straight
        .branches
        .iter()
        .find(|branch| branch.sign == 1)
        .ok_or_else(|| {
            "the straight probe has no plus branch to read the direction from".to_string()
        })?;
    if !(straight.chart_radius.is_finite() && straight.chart_radius > 0.0)
        || plus.chart_delta.len() != labels.len()
    {
        return Err("the straight probe's chart radius or delta is unusable".into());
    }
    Ok(plus
        .chart_delta
        .iter()
        .map(|d| d / straight.chart_radius)
        .collect())
}

fn quadratic(eigenvalue: f64, t: f64) -> f64 {
    0.5 * t * t * eigenvalue
}

fn named(labels: &[String], values: &[f64]) -> Vec<NamedValue> {
    labels
        .iter()
        .zip(values)
        .map(|(parameter, value)| NamedValue {
            parameter: parameter.clone(),
            value: *value,
        })
        .collect()
}

fn failed_probe(
    straight: &WeakDirectionProbe,
    labels: &[String],
    objective: &str,
    error: String,
) -> WeakDirectionProfileProbe {
    WeakDirectionProfileProbe {
        direction_index: straight.direction_index,
        eigenvalue: straight.eigenvalue,
        scaling: straight.scaling,
        chart_radius: straight.chart_radius,
        capped: straight.capped,
        unit_direction: unit_direction(straight, labels)
            .map(|d| named(labels, &d))
            .unwrap_or_default(),
        status: Status::Failed,
        nuisance_treatment: NUISANCE.into(),
        objective: objective.into(),
        anchor_objective: None,
        points: Vec::new(),
        denominators: None,
        symmetric_mean_over_prediction: None,
        error: Some(error),
    }
}

const NUISANCE: &str = "profiled over the Euclidean orthogonal complement of the direction in the \
     model's full chart coordinates (every other fixed, residual and covariance coordinate)";

fn profile_probe(
    straight: &WeakDirectionProbe,
    labels: &[String],
    direction: &[f64],
    objective: &str,
    profile: DirectionalProfile,
) -> WeakDirectionProfileProbe {
    let points: Vec<ProfileProbePoint> = profile
        .points
        .iter()
        .map(|p| ProfileProbePoint {
            t: p.t,
            status: match p.status {
                PointStatus::Evaluated => ProfileProbePointStatus::Evaluated,
                PointStatus::ProfileNotConverged => ProfileProbePointStatus::ProfileNotConverged,
                PointStatus::ProfileAtBound => ProfileProbePointStatus::ProfileAtBound,
                PointStatus::EvaluationFailed => ProfileProbePointStatus::EvaluationFailed,
            },
            profiled_objective: p.profiled_objective,
            change_from_profile_at_zero: p.change_from_profile_at_zero,
            quadratic_prediction: quadratic(straight.eigenvalue, p.t),
            gradient_max_norm: p.gradient_max_norm,
            failure: p.failure.clone(),
            unconverged_blocks: p.unconverged_blocks.clone(),
        })
        .collect();
    let d = &profile.denominators;
    // A point read at a conditional-mode search that stopped short is evaluated, and is not a clean one.
    let complete = d.evaluated == d.requested && d.unconverged_points == 0;
    let outer = |sign: f64| {
        points
            .iter()
            .filter(|p| p.t * sign > 0.0)
            .max_by(|a, b| (a.t.abs()).total_cmp(&b.t.abs()))
            .and_then(|p| p.change_from_profile_at_zero.map(|c| (p.t, c)))
    };
    let symmetric_mean_over_prediction =
        outer(1.0)
            .zip(outer(-1.0))
            .and_then(|((t, plus), (_, minus))| {
                let predicted = quadratic(straight.eigenvalue, t);
                (predicted > 0.0 && predicted.is_finite()).then(|| 0.5 * (plus + minus) / predicted)
            });
    WeakDirectionProfileProbe {
        direction_index: straight.direction_index,
        eigenvalue: straight.eigenvalue,
        scaling: straight.scaling,
        chart_radius: straight.chart_radius,
        capped: straight.capped,
        unit_direction: named(labels, direction),
        status: if complete {
            Status::Ok
        } else {
            Status::Warning
        },
        nuisance_treatment: NUISANCE.into(),
        objective: objective.into(),
        anchor_objective: profile.anchor_objective,
        points,
        denominators: Some(ProfileProbeDenominators {
            requested: d.requested,
            evaluated: d.evaluated,
            profile_not_converged: d.profile_not_converged,
            profile_at_bound: d.profile_at_bound,
            evaluation_failed: d.evaluation_failed,
            unconverged_points: d.unconverged_points,
        }),
        symmetric_mean_over_prediction,
        error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
    use mantra_geometry::curvature::CurvatureRequest;
    use mantra_geometry::profile_probes::ProfileProbeRequest;
    use mantra_geometry::{ProbeBranch, ProbeScaling};
    use mantra_information::InformationKind;
    use mantra_model::load_model_package;
    use mantra_types::{SemanticId, SubjectId};
    use serde_json::json;

    /// A one-compartment IV model with a lognormal clearance-like rate and one additive residual:
    /// chart coordinates KE, SIGMA and the variance of ETA_KE.
    fn package() -> ModelPackage {
        load_model_package(
            &serde_json::to_vec(&json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": {
                    "id": "profile-probe-model",
                    "parameters": [
                        {"id": "KE", "value": 0.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                        {"id": "SIGMA", "value": 5.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                    ],
                    "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[0.6]]}],
                    "individual_parameters": [
                        {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                            {"op": "fixed", "id": "KE"},
                            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}}
                    ],
                    "components": [{
                        "kind": "matrix_exponential", "id": "PK", "compartments": ["Central"], "transfers": [],
                        "eliminations": [{"compartment": "Central", "rate": "ke"}],
                        "dose_compartment": "Central"
                    }],
                    "endpoints": [{"id": "DV", "component": "PK",
                                   "prediction": {"compartment": {"id": "Central"}},
                                   "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
                },
                "data_bindings": [], "capability_requirements": [], "extensions": {}
            }))
            .unwrap(),
        )
        .unwrap()
        .package
    }

    fn population() -> SegmentedPopulation {
        let rows: [(&str, &[(f64, f64)]); 5] = [
            ("a", &[(2.0, 61.0), (9.0, 14.0)]),
            ("b", &[(3.0, 40.0)]),
            ("c", &[(1.5, 78.0)]),
            ("d", &[(6.0, 12.0)]),
            ("e", &[(4.0, 55.0)]),
        ];
        let mut records = Vec::new();
        for (name, observations) in rows {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(name.into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            });
            for (row, (time, value)) in observations.iter().enumerate() {
                records.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: Some(SemanticId("DV".into())),
                    subject: SubjectId(name.into()),
                    time: *time,
                    order: None,
                    source_row: row + 1,
                    event: EventKind::Observation { value: *value },
                });
            }
        }
        compile_events(&records).unwrap()
    }

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-11,
            eta_max_iterations: 400,
            ..RuntimePolicy::default()
        }
    }

    fn request(probes: Option<ProfileProbeRequest>) -> GeometryRequest {
        GeometryRequest {
            information_kind: InformationKind::PopulationLaplaceNllObservedHessian,
            finite_difference_step: 1e-4,
            weak_direction_count: 1,
            profile_probes: probes,
            ..GeometryRequest::default()
        }
    }

    #[test]
    fn without_a_probe_request_the_report_is_analyze_geometry_unchanged() {
        let plain = analyze_geometry(&package(), &population(), &policy(), &request(None)).unwrap();
        let composed = analyze_geometry_with_profile_probes(
            &package(),
            &population(),
            &policy(),
            &request(None),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&plain).unwrap(),
            serde_json::to_value(&composed).unwrap()
        );
        assert!(composed.profile_probes.is_empty());
    }

    #[test]
    fn a_probe_request_that_cannot_run_is_refused_before_any_geometry() {
        for (probes, message) in [
            (
                ProfileProbeRequest {
                    points_per_side: 0,
                    ..Default::default()
                },
                "profile_probes: points_per_side and max_iterations must be positive",
            ),
            (
                ProfileProbeRequest {
                    max_iterations: 0,
                    ..Default::default()
                },
                "profile_probes: points_per_side and max_iterations must be positive",
            ),
        ] {
            let error = analyze_geometry_with_profile_probes(
                &package(),
                &population(),
                &policy(),
                &request(Some(probes)),
            )
            .unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn each_straight_probe_gets_a_profile_along_its_own_direction_and_radius() {
        let probes = ProfileProbeRequest {
            points_per_side: 2,
            ..Default::default()
        };
        let report = analyze_geometry_with_profile_probes(
            &package(),
            &population(),
            &policy(),
            &request(Some(probes.clone())),
        )
        .unwrap();
        // The report states the request it was made under, probes included.
        assert_eq!(report.request.profile_probes, Some(probes));
        assert_eq!(
            report.profile_probes.len(),
            report.weak_direction_probes.len()
        );
        assert!(!report.profile_probes.is_empty());
        let labels = &report.information.parameters;
        for (profile, straight) in report
            .profile_probes
            .iter()
            .zip(&report.weak_direction_probes)
        {
            assert_eq!(profile.direction_index, straight.direction_index);
            assert_eq!(profile.eigenvalue, straight.eigenvalue);
            assert_eq!(profile.chart_radius, straight.chart_radius);
            assert_eq!(profile.scaling, straight.scaling);
            // The profiled direction is the plus branch's chart delta over the radius, a unit vector.
            let plus = straight.branches.iter().find(|b| b.sign == 1).unwrap();
            assert_eq!(profile.unit_direction.len(), labels.len());
            for ((named, label), delta) in profile
                .unit_direction
                .iter()
                .zip(labels)
                .zip(&plus.chart_delta)
            {
                assert_eq!(&named.parameter, label);
                assert!((named.value - delta / straight.chart_radius).abs() < 1e-12);
            }
            let norm: f64 = profile
                .unit_direction
                .iter()
                .map(|d| d.value * d.value)
                .sum();
            assert!((norm - 1.0).abs() < 1e-9, "norm^2 = {norm}");
            // 2 * 2 + 1 points on [-radius, radius], each with the declared metric's prediction.
            assert_eq!(profile.points.len(), 5);
            let denominators = profile.denominators.as_ref().unwrap();
            assert_eq!((denominators.requested, denominators.evaluated), (5, 5));
            for point in &profile.points {
                let predicted = 0.5 * point.t * point.t * straight.eigenvalue;
                assert!((point.quadratic_prediction - predicted).abs() < 1e-15);
            }
            assert_eq!(profile.points[2].t, 0.0);
            assert!((profile.points[4].t - straight.chart_radius).abs() < 1e-12);
            assert_eq!(profile.error, None);
            assert_eq!(profile.status, Status::Ok);
            // The symmetric ratio is recomputed here from the reported outer points.
            let (plus_change, minus_change) = (
                profile.points[4].change_from_profile_at_zero.unwrap(),
                profile.points[0].change_from_profile_at_zero.unwrap(),
            );
            let expected = 0.5 * (plus_change + minus_change)
                / (0.5 * profile.points[4].t * profile.points[4].t * straight.eigenvalue);
            assert!((profile.symmetric_mean_over_prediction.unwrap() - expected).abs() < 1e-12);
        }
        // Complete profiles add nothing to the report's status or diagnostics: both are the plain
        // geometry's own.
        let plain = analyze_geometry(&package(), &population(), &policy(), &request(None)).unwrap();
        assert_eq!(report.status, plain.status);
        assert_eq!(report.diagnostics.len(), plain.diagnostics.len());
        assert!(report
            .diagnostics
            .iter()
            .all(|d| !d.code.starts_with("profile_probe")));
    }

    #[test]
    fn profile_points_that_do_not_converge_make_the_report_a_warning_and_stay_in_it() {
        // One iteration cannot meet a tolerance this tight: every nuisance profile stops short.
        let probes = ProfileProbeRequest {
            points_per_side: 1,
            max_iterations: 1,
            gradient_tolerance: 1e-14,
            ..Default::default()
        };
        let report = analyze_geometry_with_profile_probes(
            &package(),
            &population(),
            &policy(),
            &request(Some(probes)),
        )
        .unwrap();
        let profile = &report.profile_probes[0];
        let denominators = profile.denominators.as_ref().unwrap();
        // Points are never dropped for not converging; they carry a status and are counted.
        assert_eq!(profile.points.len(), 3);
        assert_eq!(denominators.requested, 3);
        assert!(denominators.profile_not_converged > 0, "{denominators:?}");
        assert!(profile.points.iter().any(|p| p.status
            == mantra_geometry::profile_probes::ProfileProbePointStatus::ProfileNotConverged));
        // Every requested point is accounted for in exactly one status.
        assert_eq!(
            denominators.evaluated
                + denominators.evaluation_failed
                + denominators.profile_at_bound
                + denominators.profile_not_converged,
            denominators.requested
        );
        assert_ne!(denominators.evaluated, denominators.requested);
        assert_eq!(profile.status, Status::Warning);
        assert_eq!(report.status, Status::Warning);
        let diagnostic = report
            .diagnostics
            .iter()
            .find(|d| d.code == "profile_probe_points_incomplete")
            .expect("the incomplete profile is named");
        assert_eq!(diagnostic.status, Status::Warning);
    }

    #[test]
    fn an_unsupported_geometry_is_returned_with_its_probe_request_and_no_profiles() {
        // The observed Hessian of the plain population has no tensorial metric field, so a
        // curvature request makes the whole geometry report unsupported.
        let mut unsupported = request(Some(ProfileProbeRequest::default()));
        unsupported.information_kind = InformationKind::PopulationObservedHessian;
        unsupported.curvature = Some(CurvatureRequest::default());
        let report = analyze_geometry_with_profile_probes(
            &package(),
            &population(),
            &policy(),
            &unsupported,
        )
        .unwrap();
        assert_eq!(report.status, Status::Unsupported);
        assert!(report.profile_probes.is_empty());
        assert_eq!(
            report.request, unsupported,
            "the request is reported as made"
        );
        assert!(report
            .diagnostics
            .iter()
            .any(|d| d.code == "curvature_unsupported_for_information_kind"));
    }

    fn straight_probe(branches: Vec<ProbeBranch>, radius: f64) -> WeakDirectionProbe {
        WeakDirectionProbe {
            direction_index: 3,
            eigenvalue: 2.0,
            scaling: ProbeScaling::FixedChartRadius,
            requested_distance: 0.1,
            chart_radius: radius,
            achieved_information_distance: 0.1,
            capped: true,
            branches,
            quadratic_check: None,
        }
    }

    fn branch(sign: i8, chart_delta: Vec<f64>) -> ProbeBranch {
        ProbeBranch {
            sign,
            status: Status::Ok,
            chart_delta,
            parameter_values: Vec::new(),
            population_objective: None,
            objective_change: None,
            predictions: Vec::new(),
            error: None,
            unconverged_blocks: Vec::new(),
        }
    }

    fn labels() -> Vec<String> {
        vec!["A".into(), "B".into()]
    }

    #[test]
    fn the_unit_direction_is_the_plus_branch_delta_over_the_radius() {
        let probe = straight_probe(
            vec![branch(-1, vec![-0.06, -0.08]), branch(1, vec![0.06, 0.08])],
            0.1,
        );
        let direction = unit_direction(&probe, &labels()).unwrap();
        assert!((direction[0] - 0.6).abs() < 1e-15 && (direction[1] - 0.8).abs() < 1e-15);
    }

    #[test]
    fn a_straight_probe_that_cannot_give_a_direction_is_named_not_guessed() {
        let no_plus = straight_probe(vec![branch(-1, vec![-0.06, -0.08])], 0.1);
        assert_eq!(
            unit_direction(&no_plus, &labels()).unwrap_err(),
            "the straight probe has no plus branch to read the direction from"
        );
        for radius in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            let bad_radius = straight_probe(vec![branch(1, vec![0.06, 0.08])], radius);
            assert_eq!(
                unit_direction(&bad_radius, &labels()).unwrap_err(),
                "the straight probe's chart radius or delta is unusable",
                "radius {radius}"
            );
        }
        let wrong_length = straight_probe(vec![branch(1, vec![0.06])], 0.1);
        assert_eq!(
            unit_direction(&wrong_length, &labels()).unwrap_err(),
            "the straight probe's chart radius or delta is unusable"
        );
    }

    #[test]
    fn a_probe_whose_profile_could_not_run_is_kept_with_its_error_and_no_points() {
        let usable = straight_probe(vec![branch(1, vec![0.06, 0.08])], 0.1);
        let failed = failed_probe(
            &usable,
            &labels(),
            "LaplaceContinuous",
            "profile refused".into(),
        );
        assert_eq!(failed.status, Status::Failed);
        assert_eq!(failed.error.as_deref(), Some("profile refused"));
        assert_eq!(failed.direction_index, 3);
        assert_eq!(failed.eigenvalue, 2.0);
        assert!(failed.capped);
        assert_eq!(failed.objective, "LaplaceContinuous");
        assert!(failed.points.is_empty());
        assert!(failed.denominators.is_none());
        assert!(failed.anchor_objective.is_none());
        assert!(failed.symmetric_mean_over_prediction.is_none());
        // The direction is still reported where it can be read ...
        assert_eq!(failed.unit_direction.len(), 2);
        assert!((failed.unit_direction[1].value - 0.8).abs() < 1e-15);
        // ... and left empty, not invented, where it cannot.
        let unusable = straight_probe(Vec::new(), 0.1);
        assert!(failed_probe(&unusable, &labels(), "x", "e".into())
            .unit_direction
            .is_empty());
    }

    fn profile_point(
        t: f64,
        status: mantra_explore::PointStatus,
        change: Option<f64>,
    ) -> mantra_explore::DirectionalProfilePoint {
        mantra_explore::DirectionalProfilePoint {
            t,
            status,
            profiled_objective: change.map(|c| 10.0 + c),
            change_from_profile_at_zero: change,
            chart_coordinates: None,
            gradient_max_norm: Some(1e-7),
            failure: None,
            unconverged_blocks: Vec::new(),
        }
    }

    fn profile_of(points: Vec<mantra_explore::DirectionalProfilePoint>) -> DirectionalProfile {
        let count = |status| points.iter().filter(|p| p.status == status).count();
        DirectionalProfile {
            schema_version: "mantra.directional-profile/v1alpha1".into(),
            lineage: Lineage {
                model_sha256: String::new(),
                events_sha256: String::new(),
                request_sha256: String::new(),
                runtime_policy_sha256: String::new(),
                engine_version: String::new(),
            },
            coordinate_labels: labels(),
            anchor_coordinates: vec![0.0, 0.0],
            unit_direction: vec![0.6, 0.8],
            objective: "LaplaceContinuous".into(),
            nuisance_treatment: String::new(),
            anchor_objective: Some(10.0),
            denominators: mantra_explore::DirectionalProfileDenominators {
                requested: points.len(),
                evaluated: count(PointStatus::Evaluated),
                profile_not_converged: count(PointStatus::ProfileNotConverged),
                profile_at_bound: count(PointStatus::ProfileAtBound),
                evaluation_failed: count(PointStatus::EvaluationFailed),
                unconverged_points: 0,
            },
            points,
            block_evaluations: None,
        }
    }

    #[test]
    fn a_profile_is_read_into_a_probe_with_the_quadratic_prediction_at_each_point() {
        // eigenvalue 2, radius 0.2: the prediction at t is t^2. The outer changes are 0.0392 and
        // 0.0408, whose mean 0.04 is the prediction 0.2^2 = 0.04 at the outer points: ratio 1.
        let points = vec![
            profile_point(-0.2, PointStatus::Evaluated, Some(0.0408)),
            profile_point(-0.1, PointStatus::Evaluated, Some(0.0098)),
            profile_point(0.0, PointStatus::Evaluated, Some(0.0)),
            profile_point(0.1, PointStatus::Evaluated, Some(0.0102)),
            profile_point(0.2, PointStatus::Evaluated, Some(0.0392)),
        ];
        let straight = straight_probe(vec![branch(1, vec![0.12, 0.16])], 0.2);
        let probe = profile_probe(
            &straight,
            &labels(),
            &[0.6, 0.8],
            "LaplaceContinuous",
            profile_of(points),
        );
        assert_eq!(probe.status, Status::Ok);
        assert_eq!(probe.points.len(), 5);
        let predictions: Vec<f64> = probe
            .points
            .iter()
            .map(|p| p.quadratic_prediction)
            .collect();
        for (got, t) in predictions.iter().zip([-0.2, -0.1, 0.0, 0.1, 0.2]) {
            assert!((got - t * t).abs() < 1e-15, "{got} vs {}", t * t);
        }
        assert!((probe.symmetric_mean_over_prediction.unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(probe.anchor_objective, Some(10.0));
        assert_eq!(probe.denominators.as_ref().unwrap().evaluated, 5);
        assert_eq!(probe.unit_direction[0].parameter, "A");
        assert_eq!(probe.unit_direction[0].value, 0.6);
    }

    #[test]
    fn every_point_status_is_carried_over_and_an_incomplete_profile_is_a_warning() {
        let points = vec![
            profile_point(-0.2, PointStatus::ProfileAtBound, Some(0.05)),
            profile_point(-0.1, PointStatus::EvaluationFailed, None),
            profile_point(0.0, PointStatus::Evaluated, Some(0.0)),
            profile_point(0.1, PointStatus::ProfileNotConverged, Some(0.01)),
            profile_point(0.2, PointStatus::Evaluated, Some(0.04)),
        ];
        let straight = straight_probe(vec![branch(1, vec![0.12, 0.16])], 0.2);
        let probe = profile_probe(&straight, &labels(), &[0.6, 0.8], "x", profile_of(points));
        use mantra_geometry::profile_probes::ProfileProbePointStatus as S;
        let statuses: Vec<S> = probe.points.iter().map(|p| p.status).collect();
        assert_eq!(
            statuses,
            [
                S::ProfileAtBound,
                S::EvaluationFailed,
                S::Evaluated,
                S::ProfileNotConverged,
                S::Evaluated
            ]
        );
        assert_eq!(probe.status, Status::Warning);
        let d = probe.denominators.unwrap();
        assert_eq!(
            (
                d.requested,
                d.evaluated,
                d.profile_not_converged,
                d.profile_at_bound,
                d.evaluation_failed
            ),
            (5, 2, 1, 1, 1)
        );
        // The mean of the outer points: (0.04 + 0.05) / 2 over the prediction at t = 0.2, 0.04.
        assert!((probe.symmetric_mean_over_prediction.unwrap() - 0.5 * 0.09 / 0.04).abs() < 1e-12);
    }

    #[test]
    fn a_point_read_at_a_stopped_short_mode_search_is_marked_and_makes_the_probe_a_warning() {
        let mut points = vec![
            profile_point(-0.2, PointStatus::Evaluated, Some(0.0408)),
            profile_point(0.0, PointStatus::Evaluated, Some(0.0)),
            profile_point(0.2, PointStatus::Evaluated, Some(0.0392)),
        ];
        let straight = straight_probe(vec![branch(1, vec![0.12, 0.16])], 0.2);
        let clean = profile_probe(
            &straight,
            &labels(),
            &[0.6, 0.8],
            "x",
            profile_of(points.clone()),
        );
        assert_eq!(clean.status, Status::Ok);
        let clean_json = serde_json::to_value(&clean).unwrap();
        assert!(clean_json["points"][0].get("unconverged_blocks").is_none());
        assert!(clean_json["denominators"]
            .get("unconverged_points")
            .is_none());

        points[2].unconverged_blocks = vec!["subject 3".into()];
        let mut profile = profile_of(points);
        profile.denominators.unconverged_points = 1;
        let marked = profile_probe(&straight, &labels(), &[0.6, 0.8], "x", profile);
        assert_eq!(marked.status, Status::Warning);
        assert_eq!(marked.points[2].unconverged_blocks, ["subject 3"]);
        assert!(marked.points[0].unconverged_blocks.is_empty());
        let d = marked.denominators.unwrap();
        assert_eq!((d.evaluated, d.requested, d.unconverged_points), (3, 3, 1));
    }

    #[test]
    fn the_symmetric_ratio_is_absent_when_a_side_has_no_change_or_no_positive_prediction() {
        let straight = straight_probe(vec![branch(1, vec![0.12, 0.16])], 0.2);
        // The minus side's outer point failed: no mean to compare.
        let one_sided = vec![
            profile_point(-0.2, PointStatus::EvaluationFailed, None),
            profile_point(0.0, PointStatus::Evaluated, Some(0.0)),
            profile_point(0.2, PointStatus::Evaluated, Some(0.04)),
        ];
        let probe = profile_probe(
            &straight,
            &labels(),
            &[0.6, 0.8],
            "x",
            profile_of(one_sided),
        );
        assert!(probe.symmetric_mean_over_prediction.is_none());
        // A non-positive eigenvalue has no quadratic prediction to divide by.
        let mut flat = straight.clone();
        flat.eigenvalue = 0.0;
        let both = vec![
            profile_point(-0.2, PointStatus::Evaluated, Some(0.04)),
            profile_point(0.0, PointStatus::Evaluated, Some(0.0)),
            profile_point(0.2, PointStatus::Evaluated, Some(0.04)),
        ];
        let probe = profile_probe(&flat, &labels(), &[0.6, 0.8], "x", profile_of(both));
        assert!(probe.symmetric_mean_over_prediction.is_none());
    }
}
