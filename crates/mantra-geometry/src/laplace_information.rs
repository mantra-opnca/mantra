//! What the Laplace approximation does to the population information at a point (issue #53): the
//! observed Hessian of `LaplaceContinuous` against the observed Hessian of an `N`-node adaptive
//! Gauss-Hermite objective on the same records, over the same chart coordinates.
//!
//! The comparison is made in the reference's own metric. With `R = L L^T` the reference and `H`
//! the Laplace Hessian, the eigenvalues of `L^-1 H L^-T` are the factors by which the
//! approximation multiplies the information along each direction, whatever the coordinates'
//! units; one is agreement. Everything else (standard-error ratios, the weakest direction) is read
//! from the same two matrices, with no ridge on either.
//!
//! The reference is itself a finite grid, so it is compared with a grid of twice the nodes before
//! anything is said of Laplace against it: a reference that moves by more than
//! [`REFERENCE_RESOLUTION`] in any direction resolves nothing, and is reported so.
//!
//! Both matrices are **observed** information at the realized records and the given point, with
//! the random effects integrated out by the named rule. Neither is an expected information, and no
//! outcome here qualifies a fit or its uncertainty.

use crate::ParameterLoading;
use mantra_data::SegmentedPopulation;
use mantra_engine::{
    prior_whitening::inverse_from_cholesky, solve_cholesky_transpose_back_substitution,
};
use mantra_information::score_calibration::whiten;
use mantra_information::{
    population_agq_nll_observed_hessian_cached,
    population_laplace_nll_implicit_function_theorem_closure_subject_level_cached,
};
use mantra_model::{AgqSpec, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

type Matrix = Vec<Vec<f64>>;

/// An eigenvalue of a unit-scaled information within this fraction of the largest one's magnitude
/// of zero is numerically zero: the repository's null convention for an information operator.
pub const NULL_RELATIVE_TOLERANCE: f64 = 1e-10;

/// The largest change, as a fraction of the reference's information in any direction, that doubling
/// its nodes may make for the reference to be one.
pub const REFERENCE_RESOLUTION: f64 = 0.01;

/// What the comparison found, the first of these that holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LaplaceInformationOutcome {
    /// A subject failed under one of the rules, or its conditional-mode search stopped short: the
    /// matrices are not the population's, and nothing is read from them.
    Incomplete,
    /// The reference has a negative or numerically zero eigenvalue: it is no metric to compare in.
    ReferenceNotPositiveDefinite,
    /// Doubling the reference's nodes moves it by more than `reference_resolution_limit`.
    ReferenceUnresolved,
    /// The Laplace Hessian has a negative or numerically zero eigenvalue where the reference has
    /// none. Its eigenvalues relative to the reference are reported; it gives no standard error.
    LaplaceNotPositiveDefinite,
    /// Both are positive definite and the reference is resolved.
    Compared,
}

/// Signs of a matrix's eigenvalues in units that give the reference a unit diagonal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationInertia {
    pub positive: usize,
    pub numerically_zero: usize,
    pub negative: usize,
}

impl InformationInertia {
    fn is_positive_definite(self) -> bool {
        self.numerically_zero == 0 && self.negative == 0
    }
}

/// A direction of the coordinates, written in the reference's units (each coordinate in the
/// reciprocal square root of its own reference information), and the information each side has
/// along it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparedDirection {
    pub loadings: Vec<ParameterLoading>,
    pub reference_information: f64,
    pub laplace_information: f64,
    /// Laplace's over the reference's.
    pub information_ratio: f64,
}

/// One coordinate's marginal standard errors, the root of each inverse's diagonal entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparedStandardError {
    pub parameter: String,
    pub laplace: f64,
    pub reference: f64,
    /// Laplace's over the reference's: below one, the approximation claims too much.
    pub ratio: f64,
}

/// The `information` section of a Laplace adequacy report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LaplaceInformationComparison {
    pub outcome: LaplaceInformationOutcome,
    pub expectation: String,
    pub chart: String,
    pub random_effect_treatment: String,
    pub non_claims: String,
    /// The reference's rule, and the finer one its resolution is read from.
    pub reference: String,
    pub reference_check: String,
    pub parameters: Vec<String>,
    /// Subjects with no contribution under at least one of the three rules; they stay in the
    /// population's count.
    pub failed_subjects: Vec<SubjectId>,
    pub unconverged_subjects: Vec<SubjectId>,
    /// The observed Hessians, absent where the comparison is incomplete.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace_information: Option<Matrix>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_information: Option<Matrix>,
    pub null_relative_tolerance: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace_inertia: Option<InformationInertia>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_inertia: Option<InformationInertia>,
    /// The largest change doubling the reference's nodes makes in any direction, as a fraction of
    /// the reference's information there, and the limit above which it is unresolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_resolution: Option<f64>,
    pub reference_resolution_limit: f64,
    /// The eigenvalues of the Laplace information relative to the reference's, descending: one is
    /// agreement, above one too much information, below one too little.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_eigenvalues: Option<Vec<f64>>,
    /// The direction whose relative eigenvalue is the furthest from one, as a ratio.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub most_different_direction: Option<ComparedDirection>,
    /// The direction the reference has the least information on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weakest_direction: Option<ComparedDirection>,
    /// The angle, in degrees from 0 to 90, between it and Laplace's own weakest direction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weakest_direction_angle: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_errors: Option<Vec<ComparedStandardError>>,
}

/// What two informations over the same coordinates say of each other, the second the reference,
/// with no ridge on either. `None` fields are what the matrices do not support.
#[derive(Debug, Clone, PartialEq)]
pub struct InformationPair {
    pub inertia: InformationInertia,
    pub reference_inertia: InformationInertia,
    pub relative_eigenvalues: Option<Vec<f64>>,
    pub most_different_direction: Option<ComparedDirection>,
    pub weakest_direction: Option<ComparedDirection>,
    pub weakest_direction_angle: Option<f64>,
    pub standard_errors: Option<Vec<ComparedStandardError>>,
}

fn scaled(matrix: &[Vec<f64>], unit: &[f64]) -> Matrix {
    matrix
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .enumerate()
                .map(|(j, value)| 0.5 * (value + matrix[j][i]) * unit[i] * unit[j])
                .collect()
        })
        .collect()
}

fn inertia(eigenvalues: &[f64]) -> InformationInertia {
    let largest = eigenvalues.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let cutoff = NULL_RELATIVE_TOLERANCE * largest;
    let count = |test: &dyn Fn(f64) -> bool| eigenvalues.iter().filter(|v| test(**v)).count();
    InformationInertia {
        positive: count(&|v| v > cutoff),
        numerically_zero: count(&|v| v.abs() <= cutoff),
        negative: count(&|v| v < -cutoff),
    }
}

/// How far a relative eigenvalue is from agreement, as a ratio either way; a negative or zero one
/// is further than any positive one.
fn departure(ratio: f64) -> f64 {
    if ratio > 0.0 {
        ratio.max(1.0 / ratio)
    } else {
        f64::INFINITY
    }
}

/// Compares `matrix` with `reference` over the same coordinates.
pub fn compare_information(
    parameters: &[String],
    matrix: &[Vec<f64>],
    reference: &[Vec<f64>],
) -> Result<InformationPair> {
    let n = parameters.len();
    let square = |m: &[Vec<f64>]| m.len() == n && m.iter().all(|row| row.len() == n);
    if n == 0 || !square(matrix) || !square(reference) {
        return Err(MantraError::Validation(
            "an information comparison needs two square matrices over the same coordinates, at \
             least one of them"
                .into(),
        ));
    }
    if matrix
        .iter()
        .chain(reference)
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err(MantraError::Numerical(
            "an information to compare has an entry that is not finite".into(),
        ));
    }
    // The unit each coordinate's own information gives it: the reference's, or where that is zero
    // the other's.
    let unit: Vec<f64> = (0..n)
        .map(|i| {
            [reference[i][i], matrix[i][i]]
                .iter()
                .find(|v| **v != 0.0)
                .map_or(1.0, |v| 1.0 / v.abs().sqrt())
        })
        .collect();
    let own = scaled(matrix, &unit);
    let base = scaled(reference, &unit);
    let own_spectrum = mantra_model::eigen::symmetric_eigen(&own)?;
    let base_spectrum = mantra_model::eigen::symmetric_eigen(&base)?;
    let mut pair = InformationPair {
        inertia: inertia(&own_spectrum.values),
        reference_inertia: inertia(&base_spectrum.values),
        relative_eigenvalues: None,
        most_different_direction: None,
        weakest_direction: None,
        weakest_direction_angle: None,
        standard_errors: None,
    };
    if !pair.reference_inertia.is_positive_definite() {
        return Ok(pair);
    }
    let lower = mantra_model::cholesky(&base)?;
    let direction = |vector: &[f64]| -> ComparedDirection {
        let length = vector.iter().map(|v| v * v).sum::<f64>().sqrt();
        // A direction has no sign: its largest loading is written positive.
        let sign = vector
            .iter()
            .fold(0.0_f64, |m, v| if v.abs() > m.abs() { *v } else { m })
            .signum();
        let vector: Vec<f64> = vector.iter().map(|v| v * sign / length).collect();
        let reference_information = crate::quadratic(&base, &vector);
        let laplace_information = crate::quadratic(&own, &vector);
        ComparedDirection {
            loadings: parameters
                .iter()
                .zip(&vector)
                .map(|(parameter, loading)| ParameterLoading {
                    parameter: parameter.clone(),
                    loading: *loading,
                    squared_loading: loading * loading,
                })
                .collect(),
            reference_information,
            laplace_information,
            information_ratio: laplace_information / reference_information,
        }
    };
    let relative = mantra_model::eigen::symmetric_eigen(&whiten(&lower, &own)?)?;
    let furthest = (0..n)
        .reduce(|a, b| {
            if departure(relative.values[b]) > departure(relative.values[a]) {
                b
            } else {
                a
            }
        })
        .expect("at least one coordinate");
    pair.most_different_direction = Some(direction(&solve_cholesky_transpose_back_substitution(
        &lower,
        &relative.vectors[furthest],
    )?));
    pair.relative_eigenvalues = Some(relative.values);
    let weakest = &base_spectrum.vectors[n - 1];
    pair.weakest_direction = Some(direction(weakest));
    let cosine: f64 = weakest
        .iter()
        .zip(&own_spectrum.vectors[n - 1])
        .map(|(a, b)| a * b)
        .sum();
    pair.weakest_direction_angle =
        Some(mantra_types::math::acos(cosine.abs().min(1.0)).to_degrees());
    if pair.inertia.is_positive_definite() {
        let deviations = |m: &Matrix| -> Result<Vec<f64>> {
            let inverse = inverse_from_cholesky(&mantra_model::cholesky(m)?)?;
            Ok((0..n).map(|i| inverse[i][i].sqrt() * unit[i]).collect())
        };
        let (laplace, reference) = (deviations(&own)?, deviations(&base)?);
        pair.standard_errors = Some(
            (0..n)
                .map(|i| ComparedStandardError {
                    parameter: parameters[i].clone(),
                    laplace: laplace[i],
                    reference: reference[i],
                    ratio: laplace[i] / reference[i],
                })
                .collect(),
        );
    }
    Ok(pair)
}

/// The largest fraction of `reference`'s information that `finer` differs from it by, in any
/// direction; `None` where the reference is not positive definite.
pub fn information_resolution(
    parameters: &[String],
    finer: &[Vec<f64>],
    reference: &[Vec<f64>],
) -> Result<Option<f64>> {
    Ok(compare_information(parameters, finer, reference)?
        .relative_eigenvalues
        .map(|values| values.iter().fold(0.0, |m: f64, v| m.max((v - 1.0).abs()))))
}

/// The Laplace observed information of `population` at the plan's point against that of `spec`'s
/// adaptive grid, which is checked against a grid of twice its nodes.
pub fn analyze_laplace_information(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    spec: AgqSpec,
) -> Result<LaplaceInformationComparison> {
    crate::laplace_adequacy::reject_scope(model, "analyze_laplace_information")?;
    if spec.nodes_per_dimension < 2 {
        return Err(MantraError::Validation(
            "the reference of an information comparison needs at least 2 nodes per dimension"
                .into(),
        ));
    }
    if 2 * spec.nodes_per_dimension > mantra_model::MAX_NODES_PER_DIMENSION {
        return Err(MantraError::Validation(format!(
            "the reference of an information comparison is checked against a grid of twice its \
             nodes, so it takes at most {} nodes per dimension, not {}",
            mantra_model::MAX_NODES_PER_DIMENSION / 2,
            spec.nodes_per_dimension
        )));
    }
    let finer = AgqSpec {
        nodes_per_dimension: 2 * spec.nodes_per_dimension,
        ..spec
    };
    let (_, laplace, _, mut unconverged, _) =
        population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
            model, population, policy, None,
        )?;
    let mut failed = laplace.failed_subjects.clone();
    let mut grid = |spec: AgqSpec| -> Result<Matrix> {
        let closure =
            population_agq_nll_observed_hessian_cached(model, population, policy, spec, None)?;
        failed.extend(closure.failed_subjects);
        unconverged.extend(closure.unconverged_subjects);
        Ok(closure
            .hessian
            .ok_or_else(|| MantraError::Numerical("the grid's closure gave no Hessian".into()))?
            .information
            .values)
    };
    let reference = grid(spec)?;
    let check = grid(finer)?;
    for subjects in [&mut failed, &mut unconverged] {
        subjects.sort();
        subjects.dedup();
    }
    let parameters = laplace.information.parameters.clone();
    let mut report = LaplaceInformationComparison {
        outcome: LaplaceInformationOutcome::Incomplete,
        expectation: "observed: the second derivative of each objective at the realized records \
                      and the given point, with no expectation over records"
            .into(),
        chart: laplace.information.chart.clone(),
        random_effect_treatment: "integrated out per subject, by the one-node Laplace \
                                  approximation on one side and the named adaptive Gauss-Hermite \
                                  grid on the other, the grid's movement with the parameters \
                                  differentiated"
            .into(),
        non_claims: "not an expected information, not a qualification of a fit or of its \
                     uncertainty, and not a bound: it says what the approximation does to the \
                     information at this point and these records"
            .into(),
        reference: format!("AdaptiveGaussHermiteContinuous, {}", spec.label()),
        reference_check: format!("AdaptiveGaussHermiteContinuous, {}", finer.label()),
        parameters: parameters.clone(),
        failed_subjects: failed,
        unconverged_subjects: unconverged,
        laplace_information: None,
        reference_information: None,
        null_relative_tolerance: NULL_RELATIVE_TOLERANCE,
        laplace_inertia: None,
        reference_inertia: None,
        reference_resolution: None,
        reference_resolution_limit: REFERENCE_RESOLUTION,
        relative_eigenvalues: None,
        most_different_direction: None,
        weakest_direction: None,
        weakest_direction_angle: None,
        standard_errors: None,
    };
    if !report.failed_subjects.is_empty() || !report.unconverged_subjects.is_empty() {
        return Ok(report);
    }
    let pair = compare_information(&parameters, &laplace.information.values, &reference)?;
    report.reference_resolution = information_resolution(&parameters, &check, &reference)?;
    report.outcome = match report.reference_resolution {
        None => LaplaceInformationOutcome::ReferenceNotPositiveDefinite,
        Some(change) if change > REFERENCE_RESOLUTION => {
            LaplaceInformationOutcome::ReferenceUnresolved
        }
        Some(_) if !pair.inertia.is_positive_definite() => {
            LaplaceInformationOutcome::LaplaceNotPositiveDefinite
        }
        Some(_) => LaplaceInformationOutcome::Compared,
    };
    report.laplace_information = Some(laplace.information.values);
    report.reference_information = Some(reference);
    report.laplace_inertia = Some(pair.inertia);
    report.reference_inertia = Some(pair.reference_inertia);
    // Against a reference that resolves nothing, no ratio is reported.
    if report.outcome != LaplaceInformationOutcome::ReferenceUnresolved {
        report.relative_eigenvalues = pair.relative_eigenvalues;
        report.most_different_direction = pair.most_different_direction;
        report.weakest_direction = pair.weakest_direction;
        report.weakest_direction_angle = pair.weakest_direction_angle;
        report.standard_errors = pair.standard_errors;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("p{i}")).collect()
    }

    /// Two informations that share their eigenvectors: everything the comparison reports is known.
    #[test]
    fn a_pair_with_known_ratios_is_read_exactly_and_in_any_units() {
        let (c, s) = (0.6, 0.8);
        let of = |a: f64, b: f64| {
            vec![
                vec![c * c * a + s * s * b, c * s * (a - b)],
                vec![c * s * (a - b), s * s * a + c * c * b],
            ]
        };
        // Along (0.6, 0.8): 5 against 4; along (-0.8, 0.6): 0.5 against 1.
        let (laplace, reference) = (of(5.0, 0.5), of(4.0, 1.0));
        let pair = compare_information(&names(2), &laplace, &reference).unwrap();
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12 * b.abs().max(1.0), "{a} {b}");
        let relative = pair.relative_eigenvalues.clone().unwrap();
        close(relative[0], 1.25);
        close(relative[1], 0.5);
        close(
            pair.most_different_direction.unwrap().information_ratio,
            0.5,
        );
        // [(H^-1)_00 / (R^-1)_00]^(1/2), each inverse by hand.
        let deviation = |a: f64, b: f64| (c * c / a + s * s / b).sqrt();
        let errors = pair.standard_errors.clone().unwrap();
        close(errors[0].laplace, deviation(5.0, 0.5));
        close(errors[0].ratio, deviation(5.0, 0.5) / deviation(4.0, 1.0));
        // The same pair with the second coordinate in another unit.
        let unit = [1.0, 1e-7];
        let moved = compare_information(
            &names(2),
            &scaled(&laplace, &unit),
            &scaled(&reference, &unit),
        )
        .unwrap();
        for (a, b) in moved.relative_eigenvalues.unwrap().iter().zip(&relative) {
            close(*a, *b);
        }
        for (a, b) in moved.standard_errors.unwrap().iter().zip(&errors) {
            close(a.ratio, b.ratio);
        }
        assert_eq!(moved.inertia, pair.inertia);
    }

    #[test]
    fn an_indefinite_side_is_named_and_gives_no_standard_error() {
        let identity = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let indefinite = vec![vec![1.0, 0.0], vec![0.0, -0.2]];
        let pair = compare_information(&names(2), &indefinite, &identity).unwrap();
        assert_eq!((pair.inertia.positive, pair.inertia.negative), (1, 1));
        assert_eq!(pair.relative_eigenvalues, Some(vec![1.0, -0.2]));
        // A negative ratio is the furthest from agreement.
        let furthest = pair.most_different_direction.unwrap();
        assert!((furthest.information_ratio + 0.2).abs() < 1e-15);
        assert_eq!(pair.standard_errors, None);
        // As the reference it is no metric: nothing is read against it.
        let pair = compare_information(&names(2), &identity, &indefinite).unwrap();
        assert_eq!(pair.reference_inertia.negative, 1);
        assert_eq!(pair.relative_eigenvalues, None);
        assert_eq!(pair.weakest_direction, None);
        let resolution = information_resolution(&names(2), &identity, &indefinite).unwrap();
        assert_eq!(resolution, None);
        // A null within the repository's tolerance is a null, whatever its sign.
        for null in [1e-12, -1e-12, 0.0] {
            let matrix = vec![vec![1.0, 1.0], vec![1.0, 1.0 + null]];
            let pair = compare_information(&names(2), &matrix, &identity).unwrap();
            assert_eq!(pair.inertia.numerically_zero, 1, "{null}");
        }
    }

    #[test]
    fn matrices_that_cannot_be_compared_are_refused() {
        let identity = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert!(compare_information(&[], &[], &[]).is_err());
        assert!(compare_information(&names(3), &identity, &identity).is_err());
        let broken = vec![vec![1.0, f64::NAN], vec![f64::NAN, 1.0]];
        assert!(compare_information(&names(2), &broken, &identity).is_err());
    }
}
