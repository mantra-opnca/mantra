//! Post-fit assessment (issue #61, stage 3): the same vocabulary, evaluated at a fitted point with
//! a named realized-data operator, plus the things a fit adds to the story: how far each estimate
//! moved, whether a boundary run lines up with a null or weak subspace, how the expected design
//! looked before and after, which endpoints inform the subspaces, and a bounded look at the
//! objective along the weak directions. A local Hessian never claims to have excluded global
//! ambiguity, and bound contact alone is never called non-identifiability.

use mantra_data::SegmentedPopulation;
use mantra_engine::evaluate_population_with_approximation;
use mantra_geometry::symmetric_eigen;
use mantra_information::{information_decomposition, InformationKind};
use mantra_model::{ApproximationKind, ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{Result, Status};

use crate::assess::{assess, assess_expected_design, rollup};
use crate::report::*;
use crate::request::{AssessmentMode, IdentifiabilityRequest, OperatorSpec};

/// Eigenvalue of the fixed-coordinate projection `sum_k v_f v_f^T` above which a direction of the
/// projected span is kept (each unit eigenvector contributes at most one, so this drops only
/// directions that live almost entirely off the fixed-effect coordinates).
const PROJECTED_SPAN_FLOOR: f64 = 1e-6;
/// Displacement norm below which an alignment fraction is not reported.
const DISPLACEMENT_FLOOR: f64 = 1e-12;

pub fn assess_post_fit(
    fitted: &ExecutableModelPlan,
    start: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &IdentifiabilityRequest,
    policy: &RuntimePolicy,
    lineage: Lineage,
) -> Result<IdentifiabilityReport> {
    let mut report = assess(fitted, population, request, policy, lineage)?;
    if request.mode != AssessmentMode::PostFit {
        return Ok(report);
    }
    let Some(anchor) = report.points.first().filter(|p| p.spectrum.is_some()) else {
        // The fitted-point operator did not evaluate; there is nothing to compare or attribute.
        return Ok(report);
    };

    let labels = fitted.free_fixed_coordinate_labels();
    let p = labels.len();
    let fitted_chart = fitted.free_fixed_coordinates();
    let start_chart = start.free_fixed_coordinates();

    // The fixed-effect projection of the fitted operator's null and weak subspaces.
    let deficient: Vec<&Vec<f64>> = anchor
        .subspaces
        .iter()
        .filter(|s| matches!(s.class, DirectionClass::Null | DirectionClass::Weak))
        .flat_map(|s| s.basis.iter())
        .collect();
    let deficient_fixed = projected_fixed_basis(&deficient, p)?;
    let null_only: Vec<&Vec<f64>> = anchor
        .subspaces
        .iter()
        .filter(|s| s.class == DirectionClass::Null)
        .flat_map(|s| s.basis.iter())
        .collect();
    let weak_only: Vec<&Vec<f64>> = anchor
        .subspaces
        .iter()
        .filter(|s| s.class == DirectionClass::Weak)
        .flat_map(|s| s.basis.iter())
        .collect();

    let displacement_vector: Vec<f64> = fitted_chart
        .iter()
        .zip(&start_chart)
        .map(|(f, s)| f - s)
        .collect();
    let displacement_norm_sq: f64 = displacement_vector.iter().map(|d| d * d).sum();
    let projected_displacement = project(&deficient_fixed, &displacement_vector);
    let alignment = (displacement_norm_sq.sqrt() > DISPLACEMENT_FLOOR)
        .then(|| projected_displacement.iter().map(|d| d * d).sum::<f64>() / displacement_norm_sq);

    let ids = fitted.free_fixed_parameter_ids();
    let mut displacement = Vec::with_capacity(p);
    for (i, id) in ids.iter().enumerate() {
        let domain = fitted
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .map(|parameter| parameter.domain);
        let natural = |plan: &ExecutableModelPlan| {
            plan.model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .map_or(f64::NAN, |parameter| parameter.value)
        };
        let (start_natural, fitted_natural) = (natural(start), natural(fitted));
        let running = domain.is_some_and(|domain| {
            boundary_running(
                domain,
                start_natural,
                fitted_natural,
                request.post_fit.boundary_ratio_factor,
                request.post_fit.bounded_margin,
            )
        });
        let aligned =
            alignment.is_some_and(|a| a >= request.post_fit.displacement_alignment_threshold);
        let flag = match (running, aligned) {
            (true, true) => Some(format!(
                "ran to a boundary, and the fixed-effect displacement lies {:.0}% inside the \
                 fitted point's null/weak subspace: the boundary run is consistent with the \
                 operator's resolved deficiency",
                100.0 * alignment.unwrap_or(0.0)
            )),
            (true, false) => Some(format!(
                "ran to a boundary, but only {:.0}% of the fixed-effect displacement lies in the \
                 null/weak subspace: bound contact alone does not show non-identifiability",
                100.0 * alignment.unwrap_or(0.0)
            )),
            _ => None,
        };
        displacement.push(CoordinateDisplacement {
            coordinate: labels[i].clone(),
            start_chart: start_chart[i],
            fitted_chart: fitted_chart[i],
            chart_displacement: displacement_vector[i],
            start_natural,
            fitted_natural,
            boundary_running: running,
            deficient_component: projected_displacement.get(i).copied().unwrap_or(0.0),
            flag,
        });
    }

    // Expected-design comparison at both points (the pre-fit operator at the pre-fit point and at
    // the fitted point), and endpoint attribution of the latter on the fitted subspaces.
    let mut expected_request = request.clone();
    expected_request.mode = AssessmentMode::PreFitDesign;
    expected_request.operator = OperatorSpec::EtaZeroExpectedFim;
    // The eta-zero design operator evaluates no marginal objective.
    expected_request.marginal_approximation = Default::default();
    expected_request.evaluation_points = Vec::new();
    expected_request.ambiguity_probe = None;
    let comparison_point = |name: &str, plan: &ExecutableModelPlan| -> DesignComparisonPoint {
        let point = assess_expected_design(plan, population, &expected_request, policy);
        DesignComparisonPoint {
            point: name.into(),
            state: point.state,
            numerical_rank: point.spectrum.as_ref().map(|s| s.numerical_rank),
            null_dimension: point.spectrum.as_ref().map(|s| s.null_dimension),
            weak_dimension: point.spectrum.as_ref().map(|s| s.weak_dimension),
            null_combinations: point.null_combinations,
            error: point.error,
        }
    };
    let at_start = comparison_point("package_values (pre-fit)", start);
    let at_fitted = comparison_point("fitted_values", fitted);

    let (attribution, attribution_note) = attribute_endpoints(
        fitted,
        population,
        policy,
        request,
        &[
            (DirectionClass::Null, projected_fixed_basis(&null_only, p)?),
            (DirectionClass::Weak, projected_fixed_basis(&weak_only, p)?),
        ],
    );

    let directional_probes = match &request.post_fit.directional_probe {
        Some(spec) => directional_probes(
            fitted,
            population,
            policy,
            request.marginal_approximation,
            &report,
            spec,
            &labels,
        )?,
        None => Vec::new(),
    };

    let mut limitations = vec![
        "A local Hessian at one fitted point cannot exclude a separated alternative solution (for \
         example a flip-flop pair): only the bounded alternative-solution probe, or a profile, can \
         support such a claim, and neither proves that none exists."
            .into(),
        "The fitted-point operator is a realized-data quantity at one estimate; the pre-fit \
         expected-design result is a different operator at a different point, so their \
         disagreement is information, not an implementation error."
            .into(),
        "Bound contact is reported with the alignment of the displacement to the null/weak \
         subspace; contact alone is not evidence of non-identifiability."
            .into(),
    ];
    if request.post_fit.directional_probe.is_some() {
        limitations.push(
            "The directional objective probe is a slice along the fixed-effect components of a \
             weak direction at the fitted values of every other parameter, not a profile that \
             re-optimizes the others; use `mantra explore` for a profile."
                .into(),
        );
    }

    report.post_fit = Some(PostFitAssessment {
        expected_design_at_start: Some(at_start),
        expected_design_at_fitted: Some(at_fitted),
        comparison_note:
            "Both rows use the eta-zero expected FIM of the same design; the fitted-point \
            realized-data operator above is a different object and need not agree with either."
                .into(),
        displacement,
        displacement_alignment: alignment,
        endpoint_attribution: attribution,
        attribution_note,
        directional_probes,
        limitations,
    });
    Ok(report)
}

/// Orthonormal basis (in the `p` fixed-effect coordinates) of the span of the first `p` entries of
/// each theta-space vector. A direction living wholly in covariance or residual coordinates
/// contributes nothing; a mixed one contributes its fixed-effect shadow.
fn projected_fixed_basis(vectors: &[&Vec<f64>], p: usize) -> Result<Vec<Vec<f64>>> {
    if vectors.is_empty() || p == 0 {
        return Ok(Vec::new());
    }
    let mut gram = vec![vec![0.0; p]; p];
    for v in vectors {
        for i in 0..p {
            for j in 0..p {
                gram[i][j] += v[i] * v[j];
            }
        }
    }
    let eigen = symmetric_eigen(&gram)?;
    Ok(eigen
        .values
        .iter()
        .zip(&eigen.vectors)
        .filter(|(value, _)| **value > PROJECTED_SPAN_FLOOR)
        .map(|(_, v)| v.clone())
        .collect())
}

fn project(basis: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; vector.len()];
    for b in basis {
        let c: f64 = b.iter().zip(vector).map(|(x, y)| x * y).sum();
        for (o, x) in out.iter_mut().zip(b) {
            *o += c * x;
        }
    }
    out
}

fn boundary_running(
    domain: ParameterDomain,
    start: f64,
    fitted: f64,
    factor: f64,
    margin: f64,
) -> bool {
    let log_like = |start_gap: f64, fitted_gap: f64| -> bool {
        if start_gap <= 0.0 || !start_gap.is_finite() || !fitted_gap.is_finite() {
            return false;
        }
        let ratio = fitted_gap / start_gap;
        ratio >= factor || ratio <= 1.0 / factor
    };
    match domain {
        ParameterDomain::Real => false,
        ParameterDomain::Nonnegative | ParameterDomain::Positive => log_like(start, fitted),
        ParameterDomain::GreaterThan { lower } => log_like(start - lower, fitted - lower),
        ParameterDomain::LessThan { upper } => log_like(upper - start, upper - fitted),
        ParameterDomain::Bounded { lower, upper } => {
            let width = upper - lower;
            width > 0.0 && ((fitted - lower) / width < margin || (upper - fitted) / width < margin)
        }
    }
}

fn attribute_endpoints(
    fitted: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &IdentifiabilityRequest,
    classes: &[(DirectionClass, Vec<Vec<f64>>)],
) -> (Vec<SubspaceContributions>, String) {
    let decomposition = match information_decomposition(
        InformationKind::IndividualExpectedFimAtEtaZero,
        fitted,
        population,
        policy,
        1e-6,
    ) {
        Ok(decomposition) => decomposition,
        Err(error) => {
            return (
                Vec::new(),
                format!("endpoint attribution is unavailable: the expected information could not be evaluated at the fitted point ({error})"),
            )
        }
    };
    let mut out = Vec::new();
    for (class, basis) in classes {
        if basis.is_empty() {
            continue;
        }
        let refs: Vec<&Vec<f64>> = basis.iter().collect();
        out.push(rollup(
            &decomposition.records,
            &decomposition.information.values,
            *class,
            &refs,
            &request.time_windows,
        ));
    }
    (
        out,
        format!(
            "The observed {} Hessian has no additive per-record decomposition. Attribution uses the \
             eta-zero expected information of the same design at the fitted point (an additive \
             Gauss-Newton sum over records), projected onto the fixed-effect shadow of the fitted-point \
             operator's null and weak subspaces. It says which endpoints carry information on those \
             directions at the expected-design level, not what the observed Hessian itself attributes.",
            match request.marginal_approximation.kind() {
                ApproximationKind::AdaptiveGaussHermite(nodes) => {
                    format!("AdaptiveGaussHermiteContinuous ({})", nodes.label())
                }
                ApproximationKind::Laplace => "Laplace".to_string(),
                // Refused by the request's validation (issue #222).
                ApproximationKind::ExpectedCurvature => {
                    mantra_model::LAPLACE_EXPECTED_CURVATURE_NAME.to_string()
                }
            }
        ),
    )
}

fn directional_probes(
    fitted: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: mantra_model::MarginalApproximation,
    report: &IdentifiabilityReport,
    spec: &crate::request::DirectionalProbeSpec,
    labels: &[String],
) -> Result<Vec<DirectionalProbeReport>> {
    let Some(spectrum) = report.points.first().and_then(|p| p.spectrum.as_ref()) else {
        return Ok(Vec::new());
    };
    let p = labels.len();
    // The probes slice the objective the fit optimized: a Laplace slice of an adaptive fit's
    // ridge would test a different surface than the one the operator describes (issue #252).
    let objective_at = |plan: &ExecutableModelPlan| {
        evaluate_population_with_approximation(plan, population, policy, approximation, None, None)
    };
    let base_objective = objective_at(fitted)?.objective_value()?;
    let base = fitted.free_fixed_coordinates();
    // weakest first: directions are descending, so walk from the end, null before weak
    let mut order: Vec<&DirectionAssessment> = spectrum
        .directions
        .iter()
        .filter(|d| matches!(d.class, DirectionClass::Null | DirectionClass::Weak))
        .collect();
    order.sort_by(|a, b| a.eigenvalue.total_cmp(&b.eigenvalue));
    let basis_of = |index: usize| -> Option<Vec<f64>> {
        report.points.first().and_then(|point| {
            let class = spectrum.directions[index].class;
            let within: Vec<usize> = spectrum
                .directions
                .iter()
                .filter(|d| d.class == class)
                .map(|d| d.index)
                .collect();
            let position = within.iter().position(|i| *i == index)?;
            point
                .subspaces
                .iter()
                .find(|s| s.class == class)
                .and_then(|s| s.basis.get(position).cloned())
        })
    };
    let mut out = Vec::new();
    for direction in order.into_iter().take(spec.directions) {
        let Some(vector) = basis_of(direction.index) else {
            continue;
        };
        let fixed: Vec<f64> = vector.iter().take(p).copied().collect();
        let norm = fixed.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < 1e-9 {
            // wholly on covariance/residual coordinates: nothing to slice along fixed effects
            continue;
        }
        let unit: Vec<f64> = fixed.iter().map(|x| x / norm).collect();
        let mut points = Vec::new();
        for step in &spec.steps {
            let x: Vec<f64> = base.iter().zip(&unit).map(|(b, u)| b + step * u).collect();
            let outcome = fitted
                .with_free_fixed_coordinates(&x)
                .and_then(|plan| objective_at(&plan))
                .and_then(|evaluation| evaluation.objective_value());
            points.push(match outcome {
                Ok(objective) => DirectionalProbePoint {
                    step: *step,
                    status: Status::Ok,
                    objective_change: Some(objective - base_objective),
                    error: None,
                },
                Err(error) => DirectionalProbePoint {
                    step: *step,
                    status: Status::Failed,
                    objective_change: None,
                    error: Some(error.to_string()),
                },
            });
        }
        out.push(DirectionalProbeReport {
            direction_index: direction.index,
            class: direction.class,
            eigenvalue: direction.eigenvalue,
            fixed_effect_direction: unit
                .iter()
                .zip(labels)
                .filter(|(u, _)| u.abs() >= 1e-6)
                .map(|(u, label)| ParameterLoading {
                    parameter: label.clone(),
                    loading: *u,
                })
                .collect(),
            points,
        });
    }
    Ok(out)
}
