//! Three-way direction classification of one information matrix (issue #61).
//!
//! Classification is on eigen*directions* of the declared operator in the declared chart, and the
//! reported objects are the class *subspaces*: with a repeated eigenvalue an individual eigenvector
//! is not unique, but the span of a class is, as long as no cutoff splits the cluster (which is
//! diagnosed, not hidden).

use mantra_geometry::{symmetric_eigen, EigenSystem};
use mantra_types::math;
use mantra_types::{Diagnostic, MantraError, Result, Status};

use crate::linalg::reduced_row_echelon;
use crate::report::{
    Combination, DirectionAssessment, DirectionClass, ParameterLoading, ParameterMembership,
    ResolvedThresholds, SpectrumAssessment, SubspaceAssessment,
};
use crate::request::ThresholdSpec;

/// Magnitude below which a row-reduced coefficient is displayed as zero.
const COMBINATION_CLEAN: f64 = 1e-6;
/// Axis membership at or above this counts a coordinate as wholly inside the null subspace.
const ISOLATION_MEMBERSHIP: f64 = 1.0 - 1e-6;
/// An eigenvalue within this relative factor of a cutoff is reported as near that cutoff.
const NEAR_CUTOFF_RELATIVE: f64 = 0.1;
/// Adjacent eigenvalues closer than this relative gap are one numerical cluster.
const CLUSTER_RELATIVE_GAP: f64 = 1e-6;

pub struct MatrixAnalysis {
    pub spectrum: SpectrumAssessment,
    pub subspaces: Vec<SubspaceAssessment>,
    pub membership: Vec<ParameterMembership>,
    pub null_combinations: Vec<Combination>,
    pub estimable_combinations: Vec<Combination>,
    pub eigensystem: EigenSystem,
    pub classes: Vec<DirectionClass>,
    pub diagnostics: Vec<Diagnostic>,
    /// The operator has a materially negative eigenvalue (a numerical failure for a PSD operator,
    /// non-minimal curvature for an observed Hessian), so it is not classified cleanly.
    pub indefinite: bool,
}

pub fn resolve_thresholds(spec: &ThresholdSpec, lambda_max: f64) -> ResolvedThresholds {
    let lambda_max = lambda_max.max(0.0);
    ResolvedThresholds {
        lambda_max,
        null_cutoff: spec.null.absolute.max(spec.null.relative * lambda_max),
        weak_cutoff: spec.weak.absolute.max(spec.weak.relative * lambda_max),
        requested: *spec,
    }
}

/// Classify one eigenvalue with an uncertainty half-width. An interval that straddles a cutoff is
/// `Indeterminate`, never rounded to a side.
pub fn classify_eigenvalue(
    eigenvalue: f64,
    uncertainty: f64,
    thresholds: &ResolvedThresholds,
) -> DirectionClass {
    let low = eigenvalue - uncertainty;
    let high = eigenvalue + uncertainty;
    if high < -thresholds.null_cutoff {
        // Materially negative curvature: not "no information" but a direction along which an
        // observed operator says the point is not a minimum. It is never rounded into the null.
        DirectionClass::Indeterminate
    } else if high <= thresholds.null_cutoff {
        DirectionClass::Null
    } else if low > thresholds.weak_cutoff {
        DirectionClass::Informed
    } else if low > thresholds.null_cutoff && high <= thresholds.weak_cutoff {
        DirectionClass::Weak
    } else {
        DirectionClass::Indeterminate
    }
}

/// First-order (delta-method) standard error of each eigenvalue of `G = (1/S) sum_s s_s s_s^T`:
/// `lambda_k ~ v_k^T G v_k = (1/S) sum_s (v_k . s_s)^2`, so `SE_k = sd_s[(v_k . s_s)^2] / sqrt(S)`.
/// The eigenvector estimation error is a second-order effect and is ignored; the rule is named in
/// the report's stochastic declaration.
pub fn eigenvalue_standard_errors(scores: &[Vec<f64>], vectors: &[Vec<f64>]) -> Vec<f64> {
    let samples = scores.len() as f64;
    vectors
        .iter()
        .map(|v| {
            let squares: Vec<f64> = scores
                .iter()
                .map(|score| {
                    let projected: f64 = score.iter().zip(v).map(|(a, b)| a * b).sum();
                    projected * projected
                })
                .collect();
            let mean = squares.iter().sum::<f64>() / samples;
            let variance =
                squares.iter().map(|q| (q - mean).powi(2)).sum::<f64>() / (samples - 1.0).max(1.0);
            (variance / samples).sqrt()
        })
        .collect()
}

/// The delta-method standard error of each eigenvalue `lambda = v^T I v` of an operator that is a
/// sum over groups of per-group means, `I = sum_g (1/R_g) sum_r s_gr s_gr^T` (issue #216): the
/// groups are independent and fixed, so `Var(lambda) = sum_g Var_r[(v . s_gr)^2] / R_g`. Pooling
/// the groups' scores instead would count their differences as Monte Carlo error.
pub fn grouped_eigenvalue_standard_errors(
    groups: &[Vec<Vec<f64>>],
    vectors: &[Vec<f64>],
) -> Vec<f64> {
    vectors
        .iter()
        .map(|v| {
            groups
                .iter()
                .filter(|group| !group.is_empty())
                .map(|group| {
                    let r = group.len() as f64;
                    let squares: Vec<f64> = group
                        .iter()
                        .map(|score| {
                            let projected: f64 = score.iter().zip(v).map(|(a, b)| a * b).sum();
                            projected * projected
                        })
                        .collect();
                    let mean = squares.iter().sum::<f64>() / r;
                    let variance = squares.iter().map(|q| (q - mean).powi(2)).sum::<f64>()
                        / (r - 1.0).max(1.0);
                    variance / r
                })
                .sum::<f64>()
                .sqrt()
        })
        .collect()
}

/// The scores behind a Monte Carlo operator's eigenvalue uncertainty.
pub enum StochasticScores<'a> {
    /// Replicates of the whole population: the operator is their mean outer product.
    Replicates(&'a [Vec<f64>]),
    /// Virtual subjects grouped by template subject: the operator is the sum of each group's mean
    /// outer product.
    Grouped(&'a [Vec<Vec<f64>>]),
}

/// Scores of a Monte Carlo operator, and how many standard errors make its interval.
pub struct StochasticInput<'a> {
    pub scores: StochasticScores<'a>,
    pub half_width_se: f64,
}

pub fn analyze_matrix(
    values: &[Vec<f64>],
    parameters: &[String],
    stochastic: Option<StochasticInput<'_>>,
    spec: &ThresholdSpec,
    display_threshold: f64,
    regularization: f64,
    psd_by_construction: bool,
) -> Result<MatrixAnalysis> {
    let n = parameters.len();
    if values.len() != n || values.iter().any(|row| row.len() != n) {
        return Err(MantraError::Validation(format!(
            "operator has {n} named parameters but a {}x{} matrix",
            values.len(),
            values.first().map_or(0, Vec::len)
        )));
    }
    let eigensystem = symmetric_eigen(values)?;
    let lambda_max = eigensystem.values.iter().copied().fold(0.0_f64, f64::max);
    let thresholds = resolve_thresholds(spec, lambda_max);
    let uncertainties = stochastic.as_ref().map(|input| {
        match input.scores {
            StochasticScores::Replicates(scores) => {
                eigenvalue_standard_errors(scores, &eigensystem.vectors)
            }
            StochasticScores::Grouped(groups) => {
                grouped_eigenvalue_standard_errors(groups, &eigensystem.vectors)
            }
        }
        .into_iter()
        .map(|se| input.half_width_se * se)
        .collect::<Vec<f64>>()
    });
    let smallest = eigensystem.values.last().copied().unwrap_or(0.0);
    let psd_tolerance = thresholds.null_cutoff.max(1e-12 * lambda_max);
    let mut diagnostics = Vec::new();
    // Materially negative curvature leaves nothing to classify cleanly: for a PSD-by-construction
    // operator it is a numerical failure, for an observed Hessian it says the point is not a
    // local minimum along those directions.
    let indefinite = smallest < -psd_tolerance;
    if indefinite && psd_by_construction {
        diagnostics.push(Diagnostic {
            code: "information_not_positive_semidefinite".into(),
            status: Status::Failed,
            message: format!(
                "the operator is positive semi-definite by construction but its smallest \
                 eigenvalue is {smallest:.3e} (tolerance {psd_tolerance:.3e}); it is not classified"
            ),
            context: Default::default(),
        });
    }

    let classes: Vec<DirectionClass> = eigensystem
        .values
        .iter()
        .enumerate()
        .map(|(k, &lambda)| {
            if indefinite && psd_by_construction {
                DirectionClass::Indeterminate
            } else {
                // A negative eigenvalue of an operator not required to be PSD still counts as
                // "no positive information in this direction": it is classed by its own sign.
                let u = uncertainties.as_ref().map_or(0.0, |u| u[k]);
                classify_eigenvalue(lambda, u, &thresholds)
            }
        })
        .collect();

    if !psd_by_construction {
        let negative: Vec<usize> = eigensystem
            .values
            .iter()
            .enumerate()
            .filter(|(_, l)| **l < -thresholds.null_cutoff)
            .map(|(k, _)| k)
            .collect();
        if !negative.is_empty() {
            diagnostics.push(Diagnostic {
                code: "negative_curvature_direction".into(),
                status: Status::Warning,
                message: format!(
                    "{} eigenvalue(s) of the observed operator are materially negative (indices \
                     {negative:?}, smallest {smallest:.3e}); the point is not a local minimum of \
                     the objective along those directions, so they are left unclassified rather \
                     than called null",
                    negative.len()
                ),
                context: Default::default(),
            });
        }
    }
    boundary_diagnostics(&eigensystem.values, &classes, &thresholds, &mut diagnostics);

    let directions: Vec<DirectionAssessment> = eigensystem
        .values
        .iter()
        .enumerate()
        .map(|(k, &eigenvalue)| DirectionAssessment {
            index: k,
            eigenvalue,
            uncertainty: uncertainties.as_ref().map(|u| u[k]),
            class: classes[k],
            loadings: eigensystem.vectors[k]
                .iter()
                .zip(parameters)
                .filter(|(loading, _)| **loading * **loading >= display_threshold)
                .map(|(loading, parameter)| ParameterLoading {
                    parameter: parameter.clone(),
                    loading: *loading,
                })
                .collect(),
        })
        .collect();

    let count = |class: DirectionClass| classes.iter().filter(|c| **c == class).count();
    let null_dimension = count(DirectionClass::Null);
    let weak_dimension = count(DirectionClass::Weak);
    let informed_dimension = count(DirectionClass::Informed);
    let indeterminate_dimension = count(DirectionClass::Indeterminate);

    let resolved: Vec<f64> = eigensystem
        .values
        .iter()
        .zip(&classes)
        .filter(|(_, c)| matches!(c, DirectionClass::Weak | DirectionClass::Informed))
        .map(|(l, _)| *l)
        .collect();
    let resolved_condition_number = match (resolved.first(), resolved.last()) {
        (Some(largest), Some(smallest)) if *smallest > 0.0 => Some(largest / smallest),
        _ => None,
    };
    let positive_sum: f64 = eigensystem.values.iter().filter(|l| **l > 0.0).sum();
    let entropy_effective_rank = if positive_sum > 0.0 {
        math::exp(
            -eigensystem
                .values
                .iter()
                .filter(|l| **l > 0.0)
                .map(|l| {
                    // A subnormal eigenvalue's share can underflow to zero, where p ln p is
                    // zero in the limit (0 * ln 0 would be NaN, which a report cannot carry).
                    let p = l / positive_sum;
                    if p > 0.0 {
                        p * math::ln(p)
                    } else {
                        0.0
                    }
                })
                .sum::<f64>(),
        )
    } else {
        0.0
    };

    let mut subspaces = Vec::new();
    for class in [
        DirectionClass::Null,
        DirectionClass::Weak,
        DirectionClass::Informed,
        DirectionClass::Indeterminate,
    ] {
        let basis: Vec<Vec<f64>> = classes
            .iter()
            .zip(&eigensystem.vectors)
            .filter(|(c, _)| **c == class)
            .map(|(_, v)| v.clone())
            .collect();
        if !basis.is_empty() {
            subspaces.push(SubspaceAssessment {
                class,
                dimension: basis.len(),
                basis,
            });
        }
    }

    let membership = (0..n)
        .map(|i| {
            let mass = |class: DirectionClass| -> f64 {
                classes
                    .iter()
                    .zip(&eigensystem.vectors)
                    .filter(|(c, _)| **c == class)
                    .map(|(_, v)| v[i] * v[i])
                    .sum()
            };
            let null = mass(DirectionClass::Null);
            ParameterMembership {
                parameter: parameters[i].clone(),
                null,
                weak: mass(DirectionClass::Weak),
                informed: mass(DirectionClass::Informed),
                indeterminate: mass(DirectionClass::Indeterminate),
                isolated_null_coordinate: null >= ISOLATION_MEMBERSHIP,
            }
        })
        .collect();

    let combinations = |keep: &dyn Fn(DirectionClass) -> bool| -> Vec<Combination> {
        let rows: Vec<Vec<f64>> = classes
            .iter()
            .zip(&eigensystem.vectors)
            .filter(|(c, _)| keep(**c))
            .map(|(_, v)| v.clone())
            .collect();
        reduced_row_echelon(&rows, n, COMBINATION_CLEAN)
            .into_iter()
            .map(|row| Combination {
                terms: row
                    .into_iter()
                    .zip(parameters)
                    .filter(|(coefficient, _)| *coefficient != 0.0)
                    .map(|(loading, parameter)| ParameterLoading {
                        parameter: parameter.clone(),
                        loading,
                    })
                    .collect(),
            })
            .collect()
    };
    let null_combinations = combinations(&|c| c == DirectionClass::Null);
    let estimable_combinations = combinations(&|c| c != DirectionClass::Null);

    Ok(MatrixAnalysis {
        spectrum: SpectrumAssessment {
            eigenvalues: eigensystem.values.clone(),
            thresholds,
            numerical_rank: n - null_dimension,
            entropy_effective_rank,
            null_dimension,
            weak_dimension,
            informed_dimension,
            indeterminate_dimension,
            smallest_eigenvalue: smallest,
            symmetry_error: eigensystem.symmetry_error,
            psd_tolerance,
            regularization,
            resolved_condition_number,
            directions,
        },
        subspaces,
        membership,
        null_combinations,
        estimable_combinations,
        eigensystem,
        classes,
        diagnostics,
        indefinite,
    })
}

fn boundary_diagnostics(
    eigenvalues: &[f64],
    classes: &[DirectionClass],
    thresholds: &ResolvedThresholds,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for (cutoff_name, cutoff) in [
        ("null", thresholds.null_cutoff),
        ("weak", thresholds.weak_cutoff),
    ] {
        if cutoff <= 0.0 {
            continue;
        }
        for (k, lambda) in eigenvalues.iter().enumerate() {
            if (*lambda - cutoff).abs() <= NEAR_CUTOFF_RELATIVE * cutoff {
                diagnostics.push(Diagnostic {
                    code: "eigenvalue_near_threshold".into(),
                    status: Status::Warning,
                    message: format!(
                        "eigenvalue {k} ({lambda:.3e}) lies within {:.0}% of the {cutoff_name} \
                         cutoff {cutoff:.3e}; its class is sensitive to the threshold",
                        NEAR_CUTOFF_RELATIVE * 100.0
                    ),
                    context: Default::default(),
                });
            }
        }
    }
    for k in 0..eigenvalues.len().saturating_sub(1) {
        let (a, b) = (eigenvalues[k], eigenvalues[k + 1]);
        let scale = a.abs().max(b.abs()).max(f64::MIN_POSITIVE);
        if classes[k] != classes[k + 1] && (a - b).abs() <= CLUSTER_RELATIVE_GAP * scale {
            diagnostics.push(Diagnostic {
                code: "threshold_splits_degenerate_cluster".into(),
                status: Status::Warning,
                message: format!(
                    "eigenvalues {k} and {} are numerically equal ({a:.3e}, {b:.3e}) but fall in \
                     different classes; their subspaces are not individually well defined",
                    k + 1
                ),
                context: Default::default(),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::Threshold;

    fn spec(null_rel: f64, weak_rel: f64) -> ThresholdSpec {
        ThresholdSpec {
            null: Threshold {
                absolute: 0.0,
                relative: null_rel,
            },
            weak: Threshold {
                absolute: 0.0,
                relative: weak_rel,
            },
        }
    }

    fn names(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("p{i}")).collect()
    }

    /// A subnormal eigenvalue (as a collapsed peripheral's FIM gives, 2.6e-321 beside 4e4) has
    /// a share of the spectrum that underflows to zero; the entropy effective rank stays finite,
    /// the rank of the two informed directions, where it was NaN and the screening report that
    /// carried it could not be read back.
    #[test]
    fn a_subnormal_eigenvalue_leaves_the_entropy_effective_rank_finite() {
        let m = vec![
            vec![39262.3713682125, 0.0, 0.0, 0.0],
            vec![0.0, 5691.781763414979, 0.0, 0.0],
            vec![0.0, 0.0, 3.5039449635433475e-161, 0.0],
            vec![0.0, 0.0, 0.0, 2.61e-321],
        ];
        let analysis =
            analyze_matrix(&m, &names(4), None, &spec(1e-10, 1e-4), 0.05, 0.0, true).unwrap();
        let rank = analysis.spectrum.entropy_effective_rank;
        assert!(rank.is_finite() && (1.0..2.0).contains(&rank), "{rank}");
        assert!(serde_json::to_string(&analysis.spectrum)
            .unwrap()
            .contains("entropy_effective_rank\":1."));
    }

    #[test]
    fn diagonal_operator_is_split_into_three_classes() {
        let m = vec![
            vec![100.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1e-3, 0.0],
            vec![0.0, 0.0, 0.0, 0.0],
        ];
        let analysis =
            analyze_matrix(&m, &names(4), None, &spec(1e-8, 1e-4), 0.05, 0.0, true).unwrap();
        assert_eq!(analysis.spectrum.informed_dimension, 2);
        assert_eq!(analysis.spectrum.weak_dimension, 1);
        assert_eq!(analysis.spectrum.null_dimension, 1);
        assert_eq!(analysis.spectrum.numerical_rank, 3);
        // the exactly-zero axis is an isolated null coordinate, the others are not
        assert!(analysis.membership[3].isolated_null_coordinate);
        assert!(!analysis.membership[0].isolated_null_coordinate);
    }

    #[test]
    fn mixed_null_direction_is_reported_as_a_combination_not_two_unidentifiable_parameters() {
        // information only in the (1,-1) direction: the sum is the null combination
        let m = vec![vec![1.0, -1.0], vec![-1.0, 1.0]];
        let analysis =
            analyze_matrix(&m, &names(2), None, &spec(1e-8, 1e-4), 0.05, 0.0, true).unwrap();
        assert_eq!(analysis.spectrum.null_dimension, 1);
        assert!(analysis
            .membership
            .iter()
            .all(|m| !m.isolated_null_coordinate));
        assert!(analysis
            .membership
            .iter()
            .all(|m| (m.null - 0.5).abs() < 1e-9));
        let null = &analysis.null_combinations[0];
        assert_eq!(null.terms.len(), 2);
        assert!((null.terms[0].loading - 1.0).abs() < 1e-9);
        assert!((null.terms[1].loading - 1.0).abs() < 1e-9);
        let estimable = &analysis.estimable_combinations[0];
        assert!((estimable.terms[1].loading + 1.0).abs() < 1e-9);
    }

    #[test]
    fn monte_carlo_interval_overlapping_a_cutoff_is_indeterminate() {
        let thresholds = resolve_thresholds(&spec(1e-6, 1e-2), 100.0);
        assert_eq!(
            classify_eigenvalue(2e-4, 0.0, &thresholds),
            DirectionClass::Weak
        );
        // same estimate, but the uncertainty reaches across the null cutoff (1e-4)
        assert_eq!(
            classify_eigenvalue(2e-4, 1.5e-4, &thresholds),
            DirectionClass::Indeterminate
        );
        assert_eq!(
            classify_eigenvalue(50.0, 1.0, &thresholds),
            DirectionClass::Informed
        );
        // a clearly negative-or-zero estimate with a small interval is still null
        assert_eq!(
            classify_eigenvalue(0.0, 1e-9, &thresholds),
            DirectionClass::Null
        );
    }

    #[test]
    fn materially_indefinite_operator_is_not_classified() {
        let m = vec![vec![1.0, 0.0], vec![0.0, -0.5]];
        let analysis =
            analyze_matrix(&m, &names(2), None, &spec(1e-8, 1e-4), 0.05, 0.0, true).unwrap();
        assert!(analysis.indefinite);
        assert_eq!(analysis.spectrum.indeterminate_dimension, 2);
    }

    #[test]
    fn rank_is_invariant_under_a_diagonal_rescaling_of_the_chart() {
        let base = vec![
            vec![4.0, 2.0, 0.0],
            vec![2.0, 1.0, 0.0],
            vec![0.0, 0.0, 3.0],
        ];
        let scale = [10.0, 0.1, 1.0];
        let scaled: Vec<Vec<f64>> = (0..3)
            .map(|i| (0..3).map(|j| base[i][j] * scale[i] * scale[j]).collect())
            .collect();
        let a =
            analyze_matrix(&base, &names(3), None, &spec(1e-10, 1e-4), 0.05, 0.0, true).unwrap();
        let b = analyze_matrix(
            &scaled,
            &names(3),
            None,
            &spec(1e-10, 1e-4),
            0.05,
            0.0,
            true,
        )
        .unwrap();
        assert_eq!(a.spectrum.null_dimension, 1);
        assert_eq!(b.spectrum.null_dimension, 1);
        // eigenvalues are chart dependent even though the rank is not
        assert!((a.spectrum.eigenvalues[0] - b.spectrum.eigenvalues[0]).abs() > 1.0);
    }
}
