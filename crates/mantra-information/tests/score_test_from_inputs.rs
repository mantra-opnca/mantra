//! The score test's algebra on a hand-built score and information (issue #85): the statistic, the
//! nuisance projection and the chi-square tail against hand computations, the robust statistic's
//! two withheld cases, and the refusals of malformed inputs, each by name.

use mantra_information::score_test::{
    score_test_from, ScoreTestDeclaration, ScoreTestInputs, ScoreTestPartition,
};

fn inputs(subject_scores: Vec<Vec<f64>>) -> ScoreTestInputs {
    ScoreTestInputs {
        parameters: vec!["a".into(), "b".into(), "c".into()],
        score: vec![3.0, 2.0, 7.0],
        subject_scores,
        // `c` is uncoupled, so excluding it leaves the (a, b) block exactly.
        information: vec![
            vec![4.0, 1.0, 0.0],
            vec![1.0, 2.0, 0.0],
            vec![0.0, 0.0, 5.0],
        ],
        declaration: ScoreTestDeclaration {
            objective: "hand-built".into(),
            score: "hand-built".into(),
            information_kind: "hand-built".into(),
            information_expectation: "hand-built".into(),
            chart: "identity".into(),
            random_effect_treatment: "none".into(),
            nuisance_treatment: "profiled to first order".into(),
            reference_distribution: "chi-square".into(),
        },
    }
}

fn partition(tested: &[&str], excluded: &[&str]) -> ScoreTestPartition {
    ScoreTestPartition {
        tested: tested.iter().map(|s| s.to_string()).collect(),
        excluded: excluded.iter().map(|s| s.to_string()).collect(),
    }
}

/// Testing `a` with `b` as nuisance and `c` excluded: `B = I_ab / I_bb = 1/2`, the efficient
/// score `3 - 2/2 = 2`, the efficient information `4 - 1/2 = 7/2`, the statistic `4 / (7/2) =
/// 8/7` and the nuisance score's distance from stationarity `2^2 / 2 = 2`.
#[test]
fn a_nuisance_coordinate_is_profiled_by_the_schur_complement() {
    let subjects = vec![vec![1.0, 0.5, 3.0], vec![2.0, 1.5, 4.0]];
    let result = score_test_from(&inputs(subjects), &partition(&["a"], &["c"])).unwrap();
    assert_eq!(result.tested, vec!["a"]);
    assert_eq!(result.nuisance, vec!["b"]);
    assert_eq!(result.score, vec![3.0]);
    assert!((result.efficient_score[0] - 2.0).abs() < 1e-14);
    assert!((result.efficient_information[0][0] - 3.5).abs() < 1e-14);
    assert!((result.statistic.unwrap() - 8.0 / 7.0).abs() < 1e-14);
    assert!((result.one_step_estimate.unwrap()[0] - 2.0 / 3.5).abs() < 1e-14);
    assert!((result.nuisance_stationarity - 2.0).abs() < 1e-14);
    assert_eq!(result.degrees_of_freedom, 1);
    // Robust: the subjects' efficient scores are 1 - 0.25 and 2 - 0.75.
    let v = 0.75_f64.powi(2) + 1.25_f64.powi(2);
    assert!((result.robust.covariance[0][0] - v).abs() < 1e-14);
    assert!((result.robust.statistic.unwrap() - 4.0 / v).abs() < 1e-12);
}

/// Testing both `a` and `b` (no nuisance): the statistic is `s^T I^-1 s = 22/7`, its chi-square
/// tail on two degrees of freedom is `exp(-x/2)`, the nuisance stationarity is zero by definition,
/// and the robust statistic is withheld for its stated reason: one subject cannot estimate a 2x2
/// variance, and two collinear subjects give a singular one.
#[test]
fn the_robust_statistic_is_withheld_where_its_variance_cannot_be_estimated() {
    let one = score_test_from(
        &inputs(vec![vec![3.0, 2.0, 7.0]]),
        &partition(&["a", "b"], &["c"]),
    )
    .unwrap();
    let statistic = one.statistic.unwrap();
    assert!((statistic - 22.0 / 7.0).abs() < 1e-13);
    assert!((one.p_value.unwrap() - mantra_types::math::exp(-statistic / 2.0)).abs() < 1e-13);
    assert!((one.ln_p_value.unwrap() + statistic / 2.0).abs() < 1e-12);
    assert_eq!(one.nuisance_stationarity, 0.0);
    assert!(one.nuisance.is_empty());
    assert_eq!(one.robust.statistic, None);
    assert_eq!(one.robust.subjects, 1);
    assert_eq!(
        one.robust.withheld.as_deref(),
        Some("1 subject scores cannot estimate the variance of 2 efficient scores")
    );

    let collinear = score_test_from(
        &inputs(vec![vec![1.5, 1.0, 3.5], vec![1.5, 1.0, 3.5]]),
        &partition(&["a", "b"], &["c"]),
    )
    .unwrap();
    assert!(collinear.statistic.is_some());
    assert_eq!(collinear.robust.statistic, None);
    assert_eq!(
        collinear.robust.covariance,
        vec![vec![4.5, 3.0], vec![3.0, 2.0]]
    );
    assert!(
        collinear
            .robust
            .withheld
            .as_deref()
            .unwrap()
            .contains("not numerically positive definite"),
        "{:?}",
        collinear.robust.withheld
    );
}

/// Inputs a score test cannot be read from are refused by name: no tested coordinate, an excluded
/// label that is not a coordinate, a score or information of the wrong size, a non-finite value.
#[test]
fn malformed_inputs_are_refused_by_name() {
    let good = inputs(vec![vec![3.0, 2.0, 7.0]]);
    let message = |inputs: &ScoreTestInputs, p: &ScoreTestPartition| {
        score_test_from(inputs, p).unwrap_err().to_string()
    };
    let error = message(&good, &partition(&[], &[]));
    assert!(
        error.contains("needs at least one tested coordinate"),
        "{error}"
    );
    let error = message(&good, &partition(&["a"], &["z"]));
    assert!(
        error.contains("excluded coordinate `z` is not a coordinate of the score"),
        "{error}"
    );
    let mut short = good.clone();
    short.score.pop();
    let error = message(&short, &partition(&["a"], &[]));
    assert!(
        error.contains("a score test over 3 coordinates was given a score of length 2 and an information of size 3"),
        "{error}"
    );
    let mut ragged = good.clone();
    ragged.subject_scores[0].pop();
    let error = message(&ragged, &partition(&["a"], &[]));
    assert!(error.contains("a score test over 3 coordinates"), "{error}");
    let mut infinite = good.clone();
    infinite.information[1][1] = f64::INFINITY;
    let error = message(&infinite, &partition(&["a"], &[]));
    assert!(
        error.contains("the score or the information at the null point is not finite"),
        "{error}"
    );
}
