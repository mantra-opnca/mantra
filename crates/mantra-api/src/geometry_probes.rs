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
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{Diagnostic, Result, Status};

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
    let objective = report.provenance.objective.clone().unwrap_or_default();
    let mut probes = Vec::with_capacity(report.weak_direction_probes.len());
    for straight in &report.weak_direction_probes {
        let outcome = unit_direction(straight, &labels).and_then(|direction| {
            run_directional_profile(
                &plan,
                population,
                &DirectionalProfileRequest {
                    schema_version: DIRECTIONAL_PROFILE_REQUEST_SCHEMA.into(),
                    direction: labels
                        .iter()
                        .zip(&direction)
                        .map(|(coordinate, component)| DirectionComponent {
                            coordinate: coordinate.clone(),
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
        })
        .collect();
    let d = &profile.denominators;
    let complete = d.evaluated == d.requested;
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
        }),
        symmetric_mean_over_prediction,
        error: None,
    }
}
