use super::*;
use crate::finite_difference_gradient_hessian;

/// (eta_CL, eta_V, z_0, z_1), positive definite.
fn joint() -> Matrix {
    vec![
        vec![0.09, 0.03, 0.020, -0.04],
        vec![0.03, 0.04, 0.012, 0.01],
        vec![0.020, 0.012, 0.04, 0.006],
        vec![-0.04, 0.01, 0.006, 0.25],
    ]
}

fn congruence(t: &Matrix, omega: &Matrix) -> Matrix {
    mat_mul(&mat_mul(t, omega), &transpose(t, t.len()))
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1.0)
}

fn assert_matrix_close(a: &Matrix, b: &Matrix, tolerance: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for i in 0..a.len() {
        for j in 0..a[i].len() {
            assert!(
                close(a[i][j], b[i][j], tolerance),
                "{what} [{i}][{j}]: {} against {}",
                a[i][j],
                b[i][j]
            );
        }
    }
}

fn smallest_eigenvalue(matrix: &Matrix) -> f64 {
    let symmetric: Matrix = (0..matrix.len())
        .map(|i| {
            (0..matrix.len())
                .map(|j| 0.5 * (matrix[i][j] + matrix[j][i]))
                .collect()
        })
        .collect();
    *reference_symmetric_eigenvalues(&symmetric).last().unwrap()
}

#[test]
fn the_inverse_refuses_a_singular_matrix_and_accepts_an_empty_one() {
    assert!(reference_inverse_and_log_det(&[vec![1.0, 2.0], vec![2.0, 4.0]]).is_none());
    assert_eq!(reference_inverse_and_log_det(&[]), Some((vec![], 0.0)));
    let (inverse, log_det) =
        reference_inverse_and_log_det(&[vec![0.0, 2.0], vec![4.0, 1.0]]).unwrap();
    assert!(close(log_det, math::ln(8.0), 1e-14));
    assert_matrix_close(
        &inverse,
        &vec![vec![-0.125, 0.25], vec![0.5, 0.0]],
        1e-14,
        "inverse",
    );
}

#[test]
fn bisection_on_the_inertia_finds_separated_repeated_and_signed_eigenvalues() {
    let tridiagonal = vec![
        vec![2.0, 1.0, 0.0],
        vec![1.0, 2.0, 1.0],
        vec![0.0, 1.0, 2.0],
    ];
    let values = reference_symmetric_eigenvalues(&tridiagonal);
    let root = 2.0_f64.sqrt();
    for (value, expected) in values.iter().zip([2.0 + root, 2.0, 2.0 - root]) {
        assert!(close(*value, expected, 1e-13), "{value} against {expected}");
    }
    let repeated = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 5.0, 0.0],
        vec![0.0, 0.0, 1.0],
    ];
    let values = reference_symmetric_eigenvalues(&repeated);
    for (value, expected) in values.iter().zip([5.0, 1.0, 1.0]) {
        assert!(close(*value, expected, 1e-12), "{value} against {expected}");
    }
    // The first midpoint is exactly zero, where the leading pivot vanishes.
    let swap = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
    let values = reference_symmetric_eigenvalues(&swap);
    assert!(close(values[0], 1.0, 1e-12) && close(values[1], -1.0, 1e-12));
    let general = vec![vec![0.3, -0.7], vec![-0.7, 1.9]];
    let closed = crate::symmetric_2x2_eigenvalues(0.3, -0.7, 1.9);
    let values = reference_symmetric_eigenvalues(&general);
    assert!(close(values[0], closed[0], 1e-13) && close(values[1], closed[1], 1e-13));
}

#[test]
fn mutual_information_is_the_sum_over_canonical_correlations() {
    let omega = joint();
    for subset in [vec![0], vec![1], vec![0, 1]] {
        let association = reference_frem_association(&omega, 2, &subset).unwrap();
        let from_correlations: f64 = association
            .squared_canonical_correlations
            .iter()
            .map(|r| -0.5 * math::ln(1.0 - r))
            .sum();
        assert!(
            close(association.nats, from_correlations, 1e-11),
            "{subset:?}: {} against {from_correlations}",
            association.nats
        );
        assert!(association.nats > 1e-3);
        // A wrong implementation that adds univariate terms would not pass the chain rule below.
        // The canonical correlations are the roots of the unsymmetrized product's
        // characteristic polynomial.
        let rows = [0, 1];
        let columns: Vec<usize> = subset.iter().map(|k| 2 + k).collect();
        let (ee, _) = reference_inverse_and_log_det(&sub_matrix(&omega, &rows, &rows)).unwrap();
        let (ss, _) =
            reference_inverse_and_log_det(&sub_matrix(&omega, &columns, &columns)).unwrap();
        let product = mat_mul(
            &mat_mul(&ee, &sub_matrix(&omega, &rows, &columns)),
            &mat_mul(&ss, &sub_matrix(&omega, &columns, &rows)),
        );
        let trace = product[0][0] + product[1][1];
        let determinant = product[0][0] * product[1][1] - product[0][1] * product[1][0];
        let radius = (0.25 * trace * trace - determinant).max(0.0).sqrt();
        assert!(close(
            association.squared_canonical_correlations[0],
            0.5 * trace + radius,
            1e-11
        ));
        assert!(
            (association.squared_canonical_correlations[1] - (0.5 * trace - radius)).abs() < 1e-11
        );
        assert!(close(
            association.smallest_unexplained,
            1.0 - association.squared_canonical_correlations[0],
            1e-14
        ));
    }
    let none = reference_frem_association(&omega, 2, &[]).unwrap();
    assert_eq!(none.nats, 0.0);
    assert!(none
        .squared_canonical_correlations
        .iter()
        .all(|r| r.abs() < 1e-12));
}

#[test]
fn incremental_information_obeys_the_chain_rule_and_univariate_sums_overcount() {
    let omega = joint();
    let a = |subset: &[usize]| reference_frem_association(&omega, 2, subset).unwrap().nats;
    let step = reference_frem_incremental_association(&omega, 2, &[0], &[1]).unwrap();
    assert!(close(a(&[0, 1]), a(&[0]) + step, 1e-12));
    let other = reference_frem_incremental_association(&omega, 2, &[1], &[0, 1]).unwrap();
    assert!(close(a(&[0, 1]), a(&[1]) + other, 1e-12));
    assert_eq!(
        reference_frem_incremental_association(&omega, 2, &[0], &[]).unwrap(),
        0.0
    );
    // Correlated covariates carry shared information: a redundant pair's marginal terms add to
    // more than the pair carries.
    let mut redundant = joint();
    redundant[3] = vec![0.05, 0.03, 0.09, 0.25];
    for r in 0..3 {
        redundant[r][3] = redundant[3][r];
    }
    let a = |subset: &[usize]| {
        reference_frem_association(&redundant, 2, subset)
            .unwrap()
            .nats
    };
    assert!(a(&[0]) + a(&[1]) > a(&[0, 1]) + 1e-3);
}

#[test]
fn association_is_invariant_within_blocks_and_changes_when_an_omitted_covariate_is_mixed_in() {
    let omega = joint();
    let reference = reference_frem_association(&omega, 2, &[0]).unwrap();
    // An invertible map of the effects, a rescaling of the retained covariate, and the omitted
    // covariate replaced by a mixture of both: the same conditioning information.
    let within = vec![
        vec![1.5, -0.4, 0.0, 0.0],
        vec![0.3, 0.8, 0.0, 0.0],
        vec![0.0, 0.0, 2.0, 0.0],
        vec![0.0, 0.0, 0.7, 3.0],
    ];
    let moved = reference_frem_association(&congruence(&within, &omega), 2, &[0]).unwrap();
    assert!(close(moved.nats, reference.nats, 1e-12));
    for (a, b) in moved
        .squared_canonical_correlations
        .iter()
        .zip(&reference.squared_canonical_correlations)
    {
        assert!((a - b).abs() < 1e-12);
    }
    // The retained coordinate now carries some of the omitted covariate: another question.
    let mixing = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 2.0, 0.5],
        vec![0.0, 0.0, 0.0, 3.0],
    ];
    let mixed = reference_frem_association(&congruence(&mixing, &omega), 2, &[0]).unwrap();
    assert!((mixed.nats - reference.nats).abs() > 1e-3);
    // With both retained, any invertible map of the covariate block is within the block.
    let both = reference_frem_association(&omega, 2, &[0, 1]).unwrap();
    let mixed_both = reference_frem_association(&congruence(&mixing, &omega), 2, &[0, 1]).unwrap();
    assert!(close(both.nats, mixed_both.nats, 1e-12));
}

#[test]
fn a_nearly_determined_effect_is_reported_and_a_singular_block_is_refused() {
    // z_0 = eta_0 + noise of variance `gap`.
    let near = |gap: f64| -> Matrix {
        vec![
            vec![0.09, 0.03, 0.09],
            vec![0.03, 0.04, 0.03],
            vec![0.09, 0.03, 0.09 + gap],
        ]
    };
    let association = reference_frem_association(&near(1e-10), 2, &[0]).unwrap();
    assert!(association.smallest_unexplained < 1e-7);
    assert!(association.smallest_unexplained > 0.0);
    assert!(association.nats > 9.0 && association.nats.is_finite());
    assert!(reference_frem_association(&near(0.0), 2, &[0]).is_none());
    assert!(reference_frem_incremental_association(&near(0.0), 2, &[], &[0]).is_none());
    assert!(reference_frem_conditioning_jacobian(&near(0.0), 2, &[0]).is_none());
    // A covariate with no variance cannot be conditioned on.
    let mut flat = near(1.0);
    flat[2] = vec![0.0, 0.0, 0.0];
    flat[0][2] = 0.0;
    flat[1][2] = 0.0;
    assert!(reference_frem_association(&flat, 2, &[0]).is_none());
    assert!(reference_frem_conditioning_jacobian(&flat, 2, &[0]).is_none());
    // Nor can effects with a singular covariance be whitened.
    let degenerate = vec![
        vec![0.04, 0.04, 0.01],
        vec![0.04, 0.04, 0.01],
        vec![0.01, 0.01, 1.0],
    ];
    assert!(reference_frem_association(&degenerate, 2, &[0]).is_none());
    assert!(reference_frem_conditioning_jacobian(&degenerate, 2, &[0]).is_none());
}

fn omega_jets(omega: &Matrix, m: usize, offset: usize) -> Vec<Vec<Jet2>> {
    (0..omega.len())
        .map(|a| {
            (0..omega.len())
                .map(|b| Jet2::variable(m, offset + vech_index(a, b), omega[a][b]))
                .collect()
        })
        .collect()
}

#[test]
fn the_conditioning_jacobian_matches_jets_and_finite_differences() {
    let omega = joint();
    for subset in [vec![0], vec![1, 0], vec![0, 1]] {
        let closed = reference_frem_conditioning_jacobian(&omega, 2, &subset).unwrap();
        let (b, v, a) = jet_frem_conditioning(&omega_jets(&omega, 10, 0), 2, &subset);
        let (b_value, v_value) =
            crate::frem::reference_frem_conditional_moments(&omega, 2, &subset);
        for r in 0..2 {
            for k in 0..subset.len() {
                assert!(close(b[r][k].v, b_value[r][k], 1e-12));
                for cell in 0..10 {
                    assert!(
                        (b[r][k].g[cell] - closed.coefficients[r][k][cell]).abs() < 1e-10,
                        "dB {subset:?} {r} {k} {cell}"
                    );
                }
            }
            for c in 0..2 {
                assert!(close(v[r][c].v, v_value[r][c], 1e-12));
                for cell in 0..10 {
                    assert!((v[r][c].g[cell] - closed.remaining[r][c][cell]).abs() < 1e-10);
                }
            }
        }
        assert!(close(
            a.v,
            reference_frem_association(&omega, 2, &subset).unwrap().nats,
            1e-12
        ));
        let natural: Vec<f64> = (0..4)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| omega[i][j])
            .collect();
        let value = |cells: &[f64]| -> Result<f64, String> {
            let matrix: Matrix = (0..4)
                .map(|i| (0..4).map(|j| cells[vech_index(i, j)]).collect())
                .collect();
            Ok(reference_frem_association(&matrix, 2, &subset)
                .unwrap()
                .nats)
        };
        let (gradient, hessian) =
            finite_difference_gradient_hessian(&natural, 1e-5, &value).unwrap();
        for cell in 0..10 {
            assert!((a.g[cell] - closed.association[cell]).abs() < 1e-10);
            assert!(
                (gradient[cell] - closed.association[cell]).abs() < 1e-6,
                "dA {subset:?} {cell}: {} against {}",
                gradient[cell],
                closed.association[cell]
            );
            for other in 0..10 {
                assert!(
                    (hessian[cell][other] - a.h_at(cell, other)).abs()
                        < 2e-3 * a.h_at(cell, other).abs().max(1.0)
                );
            }
        }
    }
}

#[test]
fn second_order_jets_match_finite_differences() {
    let f = |x: &Jet2, y: &Jet2| -> Jet2 {
        x.mul(y)
            .add_constant(2.0)
            .sqrt()
            .mul(&x.exp())
            .div(&y.add_constant(3.0).ln())
            .sub(&x.recip().scale(0.3))
            .add(&y.neg().mul(y))
    };
    let point = [0.7, 1.3];
    let jet = f(
        &Jet2::variable(2, 0, point[0]),
        &Jet2::variable(2, 1, point[1]),
    );
    let value = |x: &[f64]| -> Result<f64, String> {
        Ok(f(&Jet2::constant(2, x[0]), &Jet2::constant(2, x[1])).v)
    };
    let (gradient, hessian) = finite_difference_gradient_hessian(&point, 1e-4, &value).unwrap();
    assert!(close(jet.v, value(&point).unwrap(), 1e-15));
    let matrix = jet.hessian();
    for i in 0..2 {
        assert!((jet.g[i] - gradient[i]).abs() < 1e-7);
        for j in 0..2 {
            assert!((matrix[i][j] - hessian[i][j]).abs() < 1e-5);
            assert_eq!(matrix[i][j], jet.h_at(i, j));
        }
    }
}

#[test]
fn the_delta_variance_is_the_inverse_efficient_information_not_a_submatrix() {
    let information = vec![
        vec![4.0, 1.5, -0.8],
        vec![1.5, 3.0, 0.4],
        vec![-0.8, 0.4, 2.0],
    ];
    let variance = reference_delta_variance(&information, &[1.0, 0.0, 0.0]).unwrap();
    // Schur complement of the nuisance block.
    let (nuisance, _) = reference_inverse_and_log_det(&[vec![3.0, 0.4], vec![0.4, 2.0]]).unwrap();
    let cross = [1.5, -0.8];
    let efficient = 4.0 - dot(&cross, &mat_vec(&nuisance, &cross));
    assert!(close(variance, 1.0 / efficient, 1e-13));
    assert!(variance > 1.0 / 4.0 + 1e-3);
    assert!(reference_delta_variance(&[vec![1.0, 1.0], vec![1.0, 1.0]], &[1.0, 0.0]).is_none());
}

fn linear_point() -> ReferenceLinearFremPoint {
    ReferenceLinearFremPoint {
        beta: vec![1.2, -0.4],
        sigma2: 0.05,
        mu: vec![0.1, -0.3],
        omega: joint(),
    }
}

fn linear_subject(covariates: [Option<f64>; 2]) -> ReferenceLinearFremSubject {
    let times = [0.5, 1.0, 2.5];
    ReferenceLinearFremSubject {
        y: vec![1.31, 0.62, -0.07],
        design: times.iter().map(|&t| vec![1.0, t]).collect(),
        loading: times.iter().map(|&t| vec![1.0, 0.3 * t]).collect(),
        covariates: covariates.to_vec(),
    }
}

const MASKS: [[Option<f64>; 2]; 4] = [
    [Some(0.32), Some(-0.9)],
    [Some(0.32), None],
    [None, Some(-0.9)],
    [None, None],
];

#[test]
fn natural_coordinates_round_trip() {
    let point = linear_point();
    let natural = point.natural();
    assert_eq!(natural.len(), 2 + 1 + 2 + 10);
    assert_eq!(ReferenceLinearFremPoint::at_natural(&natural, 2, 2), point);
    assert_eq!(vech_index(1, 3), vech_index(3, 1));
}

#[test]
fn the_linear_closed_forms_match_finite_differences_and_jets_under_every_mask() {
    let point = linear_point();
    let natural = point.natural();
    for mask in MASKS {
        let subject = linear_subject(mask);
        let information = reference_linear_frem_information(&subject, &point).unwrap();
        let value = |x: &[f64]| -> Result<f64, String> {
            reference_linear_frem_loglik(&subject, &ReferenceLinearFremPoint::at_natural(x, 2, 2))
                .ok_or_else(|| "singular".to_string())
        };
        let (gradient, hessian) =
            finite_difference_gradient_hessian(&natural, 1e-4, &value).unwrap();
        // The stacked density is the FREM oracle's own (#212), formed another way.
        let frem = crate::frem::reference_frem_subject_loglik(
            &crate::frem::ReferenceFremSubject {
                y: &subject.y,
                mean: &subject
                    .design
                    .iter()
                    .map(|row| dot(row, &point.beta))
                    .collect::<Vec<_>>(),
                residual_variance: &[point.sigma2; 3],
                loading: &subject.loading,
                covariates: &mask,
                unit_scale: &[1.0, 1.0],
            },
            &point.omega,
            &point.mu,
            &[crate::frem::ReferenceCovariateTransform::Identity { reference: 0.0 }; 2],
        );
        assert!(close(value(&natural).unwrap(), frem, 1e-12));
        let m = natural.len();
        let beta: Vec<Jet2> = (0..2)
            .map(|j| Jet2::variable(m, j, point.beta[j]))
            .collect();
        let mu: Vec<Jet2> = (0..2)
            .map(|k| Jet2::variable(m, 3 + k, point.mu[k]))
            .collect();
        let jet = jet_linear_frem_loglik(
            &subject,
            &beta,
            &Jet2::variable(m, 2, point.sigma2),
            &mu,
            &omega_jets(&point.omega, m, 5),
        );
        assert!(close(jet.v, frem, 1e-12));
        for k in 0..m {
            assert!(
                (information.score[k] - gradient[k]).abs() < 1e-4 * gradient[k].abs().max(1.0),
                "score {mask:?} {k}: {} against {}",
                information.score[k],
                gradient[k]
            );
            assert!((information.score[k] - jet.g[k]).abs() < 1e-9 * jet.g[k].abs().max(1.0));
            for l in 0..m {
                let exact = -jet.h_at(k, l);
                assert!(
                    (information.observed[k][l] - exact).abs() < 1e-8 * exact.abs().max(1.0),
                    "observed {mask:?} {k} {l}: {} against {exact}",
                    information.observed[k][l]
                );
                assert!(
                    (information.observed[k][l] + hessian[k][l]).abs()
                        < 2e-3 * hessian[k][l].abs().max(10.0)
                );
            }
        }
    }
}

#[test]
fn expected_information_ignores_the_values_and_never_grows_when_covariates_are_discarded() {
    let point = linear_point();
    let expected = |mask: [Option<f64>; 2]| {
        reference_linear_frem_information(&linear_subject(mask), &point)
            .unwrap()
            .expected
    };
    let full = expected(MASKS[0]);
    // Other responses and covariate values under the same design and mask.
    let mut other = linear_subject([Some(-2.0), Some(4.0)]);
    other.y = vec![0.0, 9.0, -3.0];
    assert_eq!(
        reference_linear_frem_information(&other, &point)
            .unwrap()
            .expected,
        full
    );
    let difference = |a: &Matrix, b: &Matrix| -> Matrix {
        (0..a.len())
            .map(|i| (0..a.len()).map(|j| a[i][j] - b[i][j]).collect())
            .collect()
    };
    let scale = full.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (larger, smaller) in [(0, 1), (0, 2), (1, 3), (2, 3), (0, 3)] {
        let gap = difference(&expected(MASKS[larger]), &expected(MASKS[smaller]));
        assert!(
            smallest_eigenvalue(&gap) > -1e-10 * scale,
            "the Loewner order fails from mask {larger} to {smaller}"
        );
        // Something is lost: the discarded covariate's own mean at least.
        assert!(gap.iter().flatten().any(|v| v.abs() > 1e-3));
    }
    // A realized observed information need not be ordered: this subject's is indefinite in the
    // difference.
    let observed = |mask: [Option<f64>; 2]| {
        reference_linear_frem_information(&linear_subject(mask), &point)
            .unwrap()
            .observed
    };
    assert!(smallest_eigenvalue(&difference(&observed(MASKS[0]), &observed(MASKS[3]))) < -1e-6);
    // With no information about a discarded covariate's mean, the matrix is singular there.
    let none = expected(MASKS[3]);
    assert_eq!(none[3][3], 0.0);
    assert_eq!(none[4][4], 0.0);
    // A singular stacked covariance is refused.
    let mut singular = linear_point();
    singular.sigma2 = 0.0;
    singular.omega = vec![vec![0.0; 4]; 4];
    assert!(reference_linear_frem_loglik(&linear_subject(MASKS[0]), &singular).is_none());
    assert!(reference_linear_frem_information(&linear_subject(MASKS[0]), &singular).is_none());
}

#[test]
fn louis_identity_reproduces_the_observed_information_under_every_mask() {
    let point = linear_point();
    for mask in MASKS {
        let subject = linear_subject(mask);
        let closed = reference_linear_frem_information(&subject, &point).unwrap();
        let louis = reference_linear_frem_louis(&subject, &point).unwrap();
        let m = closed.score.len();
        let scale = closed
            .observed
            .iter()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        for k in 0..m {
            assert!(
                (louis.score[k] - closed.score[k]).abs() < 1e-8 * scale,
                "Fisher's identity {mask:?} {k}: {} against {}",
                louis.score[k],
                closed.score[k]
            );
            for l in 0..m {
                assert!(
                    (louis.information[k][l] - closed.observed[k][l]).abs() < 1e-8 * scale,
                    "Louis {mask:?} {k} {l}: {} against {}",
                    louis.information[k][l],
                    closed.observed[k][l]
                );
            }
        }
        // The missing information is a covariance, and it is not small: dropping it (reporting
        // the complete-data information as the observed one) is the error the identity exists
        // to prevent.
        assert!(smallest_eigenvalue(&louis.missing) > -1e-9 * scale);
        let largest_missing = louis
            .missing
            .iter()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(largest_missing > 1e-2 * scale);
    }
    let mut singular = linear_point();
    singular.omega = vec![vec![0.0; 4]; 4];
    assert!(reference_linear_frem_louis(&linear_subject(MASKS[0]), &singular).is_none());
    assert!(reference_linear_frem_louis(&linear_subject(MASKS[3]), &singular).is_none());
}

#[test]
fn quadrature_reproduces_the_linear_closed_forms_with_missing_covariates() {
    let point = linear_point();
    let m = point.natural().len();
    for mask in MASKS {
        let subject = linear_subject(mask);
        let closed = reference_linear_frem_information(&subject, &point).unwrap();
        let loglik = reference_linear_frem_loglik(&subject, &point).unwrap();
        let beta: Vec<Jet2> = (0..2)
            .map(|j| Jet2::variable(m, j, point.beta[j]))
            .collect();
        let sigma2 = Jet2::variable(m, 2, point.sigma2);
        let mu: Vec<Jet2> = (0..2)
            .map(|k| Jet2::variable(m, 3 + k, point.mu[k]))
            .collect();
        let omega = omega_jets(&point.omega, m, 5);
        let response = |eta: &[f64]| -> Jet2 {
            let mut total = Jet2::constant(m, 0.0);
            for i in 0..subject.y.len() {
                let mean = beta[0]
                    .scale(subject.design[i][0])
                    .add(&beta[1].scale(subject.design[i][1]))
                    .add_constant(dot(&subject.loading[i], eta));
                total = total.add(&jet_normal_loglik(subject.y[i], &mean, &sigma2));
            }
            total
        };
        let marginal = reference_frem_quadrature_marginal(
            &response,
            &ReferenceFremJoint {
                omega: &omega,
                mu: &mu,
                covariates: &mask,
            },
            5,
        )
        .unwrap();
        assert_eq!(marginal.nodes_evaluated, 25);
        assert_eq!(marginal.nodes_without_density, 0);
        assert_eq!(marginal.mode.len(), 2);
        assert!(
            close(marginal.loglik, loglik, 1e-10),
            "{mask:?} {} {}",
            marginal.loglik,
            loglik
        );
        let scale = closed
            .observed
            .iter()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        for k in 0..m {
            assert!(
                (marginal.score[k] - closed.score[k]).abs() < 1e-7 * scale,
                "score {mask:?} {k}: {} against {}",
                marginal.score[k],
                closed.score[k]
            );
            for l in 0..m {
                assert!(
                    (marginal.observed_information[k][l] - closed.observed[k][l]).abs()
                        < 1e-6 * scale,
                    "information {mask:?} {k} {l}: {} against {}",
                    marginal.observed_information[k][l],
                    closed.observed[k][l]
                );
                let louis = marginal.expected_complete[k][l] - marginal.missing[k][l];
                assert!((louis - marginal.observed_information[k][l]).abs() < 1e-8 * scale);
            }
        }
    }
}

/// A one-compartment oral subject with log-normal CL and V, additive error and two covariates,
/// over `[ln CL, ln V, ln KA, ln sigma2, mu_0, mu_1, vech(Omega)]`.
fn nonlinear_marginal(
    theta: &[f64],
    covariates: &[Option<f64>; 2],
    nodes: usize,
) -> Option<ReferenceFremMarginal> {
    let m = theta.len();
    let times = [0.5, 1.0, 2.0, 4.0, 8.0];
    let y = [3.1, 4.4, 4.6, 3.2, 1.5];
    let parameter = |i: usize| Jet2::variable(m, i, theta[i]);
    let (lcl, lv, ka, sigma2) = (
        parameter(0),
        parameter(1),
        parameter(2).exp(),
        parameter(3).exp(),
    );
    let mu = [parameter(4), parameter(5)];
    let omega: Vec<Vec<Jet2>> = (0..4)
        .map(|a| (0..4).map(|b| parameter(6 + vech_index(a, b))).collect())
        .collect();
    let response = |eta: &[f64]| -> Jet2 {
        let cl = lcl.add_constant(eta[0]).exp();
        let v = lv.add_constant(eta[1]).exp();
        let mut total = Jet2::constant(m, 0.0);
        for (time, observation) in times.iter().zip(y) {
            let prediction = jet_one_compartment_oral(100.0, &cl, &v, &ka, *time);
            total = total.add(&jet_normal_loglik(observation, &prediction, &sigma2));
        }
        total
    };
    reference_frem_quadrature_marginal(
        &response,
        &ReferenceFremJoint {
            omega: &omega,
            mu: &mu,
            covariates,
        },
        nodes,
    )
}

fn nonlinear_theta() -> Vec<f64> {
    let mut theta = vec![
        math::ln(2.0),
        math::ln(15.0),
        math::ln(1.1),
        math::ln(0.09),
        0.1,
        -0.3,
    ];
    let omega = joint();
    for a in 0..4 {
        for b in 0..=a {
            theta.push(omega[a][b]);
        }
    }
    theta
}

#[test]
fn the_nonlinear_marginal_converges_in_nodes_and_its_derivatives_are_those_of_its_value() {
    let theta = nonlinear_theta();
    for mask in [[Some(0.32), Some(-0.9)], [None, Some(-0.9)], [None, None]] {
        // Five nodes are within 2e-5 nats of the limit here, fourteen within 1e-10.
        let coarse = nonlinear_marginal(&theta, &mask, 14).unwrap();
        let fine = nonlinear_marginal(&theta, &mask, 20).unwrap();
        assert!(
            (coarse.loglik - fine.loglik).abs() < 1e-9,
            "{mask:?}: {} against {}",
            coarse.loglik,
            fine.loglik
        );
        let scale = fine
            .observed_information
            .iter()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        for k in 0..theta.len() {
            assert!((coarse.score[k] - fine.score[k]).abs() < 1e-5 * scale);
            for l in 0..theta.len() {
                assert!(
                    (coarse.observed_information[k][l] - fine.observed_information[k][l]).abs()
                        < 1e-4 * scale
                );
            }
        }
        // Differences of the value re-solve the mode and move the nodes at every point: one
        // missing pattern is enough to tell the derivatives of the sum from something else.
        if mask == [None, Some(-0.9)] {
            let value = |x: &[f64]| -> Result<f64, String> {
                nonlinear_marginal(x, &mask, 10)
                    .map(|marginal| marginal.loglik)
                    .ok_or_else(|| "no mode".to_string())
            };
            let (gradient, hessian) =
                finite_difference_gradient_hessian(&theta, 1e-4, &value).unwrap();
            for k in 0..theta.len() {
                assert!(
                    (fine.score[k] - gradient[k]).abs() < 1e-4 * scale,
                    "score {k}: {} against {}",
                    fine.score[k],
                    gradient[k]
                );
                for l in 0..theta.len() {
                    assert!(
                        (fine.observed_information[k][l] + hessian[k][l]).abs() < 5e-3 * scale,
                        "information {k} {l}: {} against {}",
                        fine.observed_information[k][l],
                        -hessian[k][l]
                    );
                }
            }
        }
        // The response model is not linear, so the conditional distribution is not Gaussian and
        // the missing information is what a one-term expansion would get wrong.
        assert!(smallest_eigenvalue(&fine.missing) > -1e-9 * scale);
    }
    // A covariate that is not observed leaves no information about its mean.
    let hidden = nonlinear_marginal(&theta, &[None, Some(-0.9)], 7).unwrap();
    assert!(hidden.score[4].abs() < 1e-12);
    assert!(hidden.observed_information[4][4].abs() < 1e-12);
}

#[test]
fn a_marginal_with_no_mode_or_no_finite_node_is_refused() {
    let omega = omega_jets(&joint(), 10, 0);
    let mu = [Jet2::constant(10, 0.0), Jet2::constant(10, 0.0)];
    let joint = ReferenceFremJoint {
        omega: &omega,
        mu: &mu,
        covariates: &[None, None],
    };
    let nowhere = |_: &[f64]| Jet2::constant(10, f64::NAN);
    assert!(reference_frem_quadrature_marginal(&nowhere, &joint, 3).is_none());
    // Finite only next to the origin: a mode is found and no node of an even rule lands there.
    let pinhole = |eta: &[f64]| {
        Jet2::constant(
            10,
            if eta.iter().all(|e| e.abs() < 1e-2) {
                0.0
            } else {
                f64::NAN
            },
        )
    };
    assert!(reference_frem_quadrature_marginal(&pinhole, &joint, 2).is_none());
    // Finite at the origin alone: the differences around it have no value.
    let point = |eta: &[f64]| {
        Jet2::constant(
            10,
            if eta.iter().all(|e| e.abs() < 1e-7) {
                0.0
            } else {
                f64::NAN
            },
        )
    };
    assert!(reference_frem_quadrature_marginal(&point, &joint, 3).is_none());
    // A density with no value far out loses those nodes and keeps the rest.
    let walled = |eta: &[f64]| {
        Jet2::constant(
            10,
            if eta.iter().all(|e| e.abs() < 0.6) {
                0.0
            } else {
                f64::NAN
            },
        )
    };
    let kept = reference_frem_quadrature_marginal(&walled, &joint, 9).unwrap();
    assert!(kept.nodes_without_density > 0 && kept.nodes_without_density < kept.nodes_evaluated);
    assert!(kept.loglik < 0.0 && kept.loglik.is_finite());
    // A density that grows without bound has no curvature to scale a rule by.
    let unbounded = |eta: &[f64]| Jet2::constant(10, 1e4 * eta[0] * eta[0]);
    assert!(reference_frem_quadrature_marginal(&unbounded, &joint, 3).is_none());
}

#[test]
fn the_oral_concentration_has_no_value_at_the_equal_rate_limit_or_at_a_rate_that_is_not_a_number() {
    let one = |value: f64| Jet2::constant(1, value);
    let regular = jet_one_compartment_oral(100.0, &one(2.0), &one(15.0), &one(1.1), 2.0);
    assert!(close(
        regular.v,
        crate::one_compartment_oral(100.0, 2.0, 15.0, 1.1, 2.0),
        1e-14
    ));
    assert!(
        jet_one_compartment_oral(100.0, &one(3.0), &one(2.0), &one(1.5), 2.0)
            .v
            .is_nan()
    );
    assert!(
        jet_one_compartment_oral(100.0, &one(f64::NAN), &one(2.0), &one(1.5), 2.0)
            .v
            .is_nan()
    );
}

#[test]
fn the_density_from_a_standard_deviation_is_the_density_from_its_variance() {
    let mean = Jet2::variable(2, 0, 1.3);
    let sd = Jet2::variable(2, 1, 0.4);
    let from_sd = jet_normal_loglik_sd(0.9, &mean, &sd);
    let from_variance = jet_normal_loglik(0.9, &mean, &sd.mul(&sd));
    assert!(close(from_sd.v, from_variance.v, 1e-14));
    for i in 0..2 {
        assert!((from_sd.g[i] - from_variance.g[i]).abs() < 1e-12);
        for j in 0..2 {
            assert!((from_sd.h_at(i, j) - from_variance.h_at(i, j)).abs() < 1e-11);
        }
    }
    // A standard deviation whose square underflows still has a density.
    let tiny = Jet2::constant(2, 1e-170);
    assert!(jet_normal_loglik_sd(0.0, &Jet2::constant(2, 0.0), &tiny)
        .v
        .is_finite());
    assert!(
        !jet_normal_loglik(0.0, &Jet2::constant(2, 0.0), &tiny.mul(&tiny))
            .v
            .is_finite()
    );
}
