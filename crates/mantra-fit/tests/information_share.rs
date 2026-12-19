//! The information share of a population prior (`docs/population-priors.md` section 6, issues #202
//! and #383) against the closed form of the generalized eigenproblem `P v = lambda (I + P) v`.

use mantra_fit::population_prior::information_share;

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("c{i}")).collect()
}

#[test]
fn diagonal_curvatures_share_coordinate_by_coordinate() {
    // lambda_j = p_j / (i_j + p_j): 4/8 = 0.5 (not above one half) and 9/10 = 0.9.
    let share = information_share(
        &[vec![4.0, 0.0], vec![0.0, 1.0]],
        &[vec![4.0, 0.0], vec![0.0, 9.0]],
        &names(2),
        10,
    )
    .unwrap();
    assert!(share.unavailable.is_none());
    assert_eq!(share.directions.len(), 2);
    assert!((share.directions[0].share - 0.9).abs() < 1e-14);
    assert!((share.directions[1].share - 0.5).abs() < 1e-14);
    assert_eq!(share.prior_dominated, 1);
    assert!(share.directions[0].prior_dominated && !share.directions[1].prior_dominated);
    // The dominated direction is the second coordinate.
    assert!(share.directions[0].direction[0].abs() < 1e-12);
    assert!((share.directions[0].direction[1].abs() - 1.0).abs() < 1e-12);
    // N P_jj / I_jj: 10 * 4 / 4 = 10 and 10 * 9 / 1 = 90.
    let counts: Vec<f64> = share
        .subject_equivalent
        .iter()
        .map(|s| s.subjects.unwrap())
        .collect();
    assert_eq!(counts, vec![10.0, 90.0]);
    assert_eq!(share.subject_equivalent[1].mean_subject_information, 0.1);
}

#[test]
fn a_prior_rescuing_a_rank_deficient_likelihood_dominates_the_unidentified_direction() {
    // I = [[1, 1], [1, 1]] carries nothing along (1, -1): there lambda = 1, the prior alone.
    // Along (1, 1), I v = 2 v and lambda = 1 / (2 + 1).
    let share = information_share(
        &[vec![1.0, 1.0], vec![1.0, 1.0]],
        &[vec![1.0, 0.0], vec![0.0, 1.0]],
        &names(2),
        5,
    )
    .unwrap();
    assert!(share.unavailable.is_none(), "{:?}", share.unavailable);
    assert!((share.directions[0].share - 1.0).abs() < 1e-12);
    assert!((share.directions[1].share - 1.0 / 3.0).abs() < 1e-12);
    let d = &share.directions[0].direction;
    assert!((d[0] + d[1]).abs() < 1e-12 && (d[0].abs() - 1.0).abs() < 1e-12);
    assert_eq!(share.prior_dominated, 1);
}

#[test]
fn a_correlated_prior_against_an_independent_oracle() {
    // A 3 x 3 case, every eigenvalue of the generalized problem checked by its defining equation:
    // det(P - lambda (I + P)) = 0, and (P - lambda (I + P)) x = 0 along the reported direction.
    let i = vec![
        vec![5.0, 1.0, 0.5],
        vec![1.0, 2.0, 0.2],
        vec![0.5, 0.2, 0.7],
    ];
    let p = vec![
        vec![2.0, -0.6, 0.0],
        vec![-0.6, 1.5, 0.3],
        vec![0.0, 0.3, 4.0],
    ];
    let share = information_share(&i, &p, &names(3), 12).unwrap();
    assert!(share.unavailable.is_none());
    for d in &share.directions {
        let l = d.share;
        let residual: Vec<f64> = (0..3)
            .map(|r| {
                (0..3)
                    .map(|c| (p[r][c] - l * (i[r][c] + p[r][c])) * d.direction[c])
                    .sum::<f64>()
            })
            .collect();
        let size = residual.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(size < 1e-11, "share {l}: residual {residual:?}");
        assert!((0.0..=1.0).contains(&l));
    }
    let shares: Vec<f64> = share.directions.iter().map(|d| d.share).collect();
    let sorted = {
        let mut s = shares.clone();
        s.sort_by(|a, b| b.partial_cmp(a).unwrap());
        s
    };
    assert_eq!(shares, sorted, "largest share first");
}

#[test]
fn an_indefinite_curvature_has_no_share_and_says_which() {
    let prior = information_share(
        &[vec![4.0, 0.0], vec![0.0, 4.0]],
        &[vec![-1.0, 0.0], vec![0.0, 1.0]],
        &names(2),
        3,
    )
    .unwrap();
    let why = prior.unavailable.unwrap();
    assert!(why.contains("the prior's Hessian"), "{why}");
    assert!(prior.directions.is_empty() && prior.prior_dominated == 0);

    let likelihood = information_share(
        &[vec![4.0, 0.0], vec![0.0, -0.5]],
        &[vec![1.0, 0.0], vec![0.0, 1.0]],
        &names(2),
        3,
    )
    .unwrap();
    assert!(likelihood
        .unavailable
        .unwrap()
        .contains("the likelihood metric"));

    let neither = information_share(
        &[vec![1.0, 0.0], vec![0.0, -2.0]],
        &[vec![1.0, 0.0], vec![0.0, 1.0]],
        &names(2),
        3,
    )
    .unwrap();
    assert!(neither
        .unavailable
        .unwrap()
        .contains("not positive definite"));
}
