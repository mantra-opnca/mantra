//! A weighted chi-square reference for a score statistic (issue #195).
//!
//! The score test of [`crate::score_test`] reads `T = u' I_eff^-1 u` against `chi-square(k)`, which
//! is its law when the efficient score's covariance is the efficient information `I_eff` (the
//! information equality). When the declared information is a misscaled curvature (an observed
//! Hessian away from its expectation, a Laplace-approximate objective whose curvature and score
//! variability differ, a first-order information), the first-order law of the same statistic is
//! instead
//!
//! $$
//! T \overset{a}{\sim} \sum_{j=1}^{k} \rho_j Z_j^2,\qquad
//! \rho = \mathrm{eig}\left(I_{\mathrm{eff}}^{-1/2}\, J_{\mathrm{eff}}\, I_{\mathrm{eff}}^{-1/2}\right),
//! $$
//!
//! with `J_eff` the covariance of the *efficient* scores `u_i = s_i,psi - B s_i,lambda`, the same
//! `B = I_psi,lambda I_lambda,lambda^-1` that gives `I_eff` and `u` (Kent 1982 / Rao and Scott: the
//! nuisance projection is one, not an independently chosen Schur complement of `J`). It is estimated
//! by `V = sum_i u_i u_i'`, uncentered because the nuisance scores of a fitted null sum to zero and
//! the tested ones have mean zero under the null. The reference is
//! [`mantra_model::weighted_chi_square::WeightedChiSquare`].
//!
//! What this reference is and is not, stated with every result:
//!
//! - It fixes the scale of the statistic's variability. It does not repair a score bias: a Laplace
//!   approximation whose limiting target has shifted away from the scientific null has an expected
//!   score that is not zero at that null, and no sandwich recentres it (Ogden 2017).
//! - The weights are estimated. The optional subject bootstrap resamples the efficient scores
//!   (with the information held at its declared value: the bootstrap carries the variability of
//!   `V`, not of an information that is itself a Monte Carlo average or a Hessian) and reports the
//!   spread of the weights and of the critical values, with no refit of anything.
//! - `rho` is the same at first order for the likelihood-ratio statistic of the same hypothesis
//!   (`T_LR = u' I_eff^-1 u + o_p(1)`); how much finite-sample error each statistic has about it is a
//!   question for evidence, not for this derivation.

use crate::score_test::{partitioned_scores, ScoreTestInputs, ScoreTestPartition, ScoreTestResult};
use mantra_engine::{solve_cholesky_forward_substitution, KeyedRng};
use mantra_manifolds::symmetric_eigenvalues;
use mantra_model::weighted_chi_square::WeightedChiSquare;
use mantra_model::{chi_square, cholesky};
use mantra_types::quantile::{quantile, QuantileType};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The reference distribution a weighted reference reads its p-values from.
pub const WEIGHTED_REFERENCE_DISTRIBUTION: &str = "weighted_chi_square_first_order_asymptotic";

/// What the weights are.
pub const WEIGHTED_REFERENCE_WEIGHTS: &str = "eigenvalues of I_eff^-1/2 V I_eff^-1/2 with V the \
    uncentered sum of the subjects' efficient scores' outer products and I_eff the declared \
    efficient information";

/// What the reference does not do.
pub const WEIGHTED_REFERENCE_SCOPE: &str = "fixes the scale of the statistic's variability at the \
    declared null; does not repair a score bias of the approximate objective (a limiting target \
    shifted from the scientific null), a finite-sample departure from the first-order law, or an \
    unconverged null fit";

/// Significance levels a request that names none reports critical values at.
pub fn default_levels() -> Vec<f64> {
    vec![0.05]
}

/// The percentile interval of the weights' bootstrap.
const BOOTSTRAP_INTERVAL: (f64, f64) = (0.025, 0.975);

/// A weighted reference to compute beside a score test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeightedReferenceRequest {
    /// Levels `alpha` at which the critical value `P(Q > c) = alpha` is reported, beside the
    /// chi-square's.
    #[serde(default = "default_levels")]
    pub levels: Vec<f64>,
    /// A subject bootstrap of the weights; absent for none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<WeightBootstrap>,
}

impl Default for WeightedReferenceRequest {
    fn default() -> Self {
        Self {
            levels: default_levels(),
            bootstrap: None,
        }
    }
}

/// A seeded nonparametric bootstrap over subjects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeightBootstrap {
    pub draws: usize,
    pub seed: u64,
}

/// One level's critical value against the chi-square's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CriticalValue {
    pub level: f64,
    pub chi_square: f64,
    pub weighted: f64,
    /// The bootstrap's percentile interval (2.5%, 97.5%) of the weighted critical value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_interval: Option<(f64, f64)>,
}

/// The bootstrap's summary: nothing is dropped, a draw whose weights have no distribution is counted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeightBootstrapSummary {
    pub draws: usize,
    pub seed: u64,
    /// Draws whose resampled variance had no weights (`V` not numerically positive semidefinite,
    /// or a spread beyond the series' reach).
    pub failed: usize,
    /// Percentile interval (2.5%, 97.5%) of each weight, in descending order of weight.
    pub weight_intervals: Vec<(f64, f64)>,
    /// Percentile interval of the p-value of the observed statistic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_value_interval: Option<(f64, f64)>,
}

/// The weighted reference of one score test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeightedReference {
    pub reference_distribution: String,
    pub weights_definition: String,
    pub scope: String,
    pub degrees_of_freedom: usize,
    /// The weights, descending; absent where there are none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weights: Vec<f64>,
    /// `P(Q > T)` for the information statistic `T`.
    pub p_value: Option<f64>,
    /// Absolute bound on every probability above (the series' unused mass).
    pub truncation_bound: Option<f64>,
    pub critical_values: Vec<CriticalValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<WeightBootstrapSummary>,
    /// Why there is no reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub withheld: Option<String>,
}

/// `L^-1 M L^-T` for the lower factor `L` of the efficient information: the matrix whose
/// eigenvalues are those of `I_eff^-1 M`.
pub fn whiten(lower: &[Vec<f64>], matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = matrix.len();
    let columns = |m: &[Vec<f64>]| -> Result<Vec<Vec<f64>>> {
        (0..n)
            .map(|j| {
                let column: Vec<f64> = (0..n).map(|i| m[i][j]).collect();
                solve_cholesky_forward_substitution(lower, &column)
            })
            .collect()
    };
    // With A = L^-1 M, columns(M)[j] is column j of A, i.e. row j of A^T: `left` as a matrix
    // is A^T. Its columns solved against L are the columns of L^-1 A^T = L^-1 M^T L^-T.
    let left = columns(matrix)?;
    let both = columns(&left)?;
    Ok((0..n)
        .map(|i| (0..n).map(|j| both[j][i]).collect())
        .collect())
}

/// The weights of `V` against the efficient information with lower factor `lower`, descending.
/// An eigenvalue negative beyond rounding is a named error: `V` is a sum of outer products.
fn weights_of(lower: &[Vec<f64>], variance: &[Vec<f64>]) -> Result<Vec<f64>> {
    let whitened = whiten(lower, variance)?;
    let symmetric: Vec<Vec<f64>> = (0..whitened.len())
        .map(|i| {
            (0..whitened.len())
                .map(|j| 0.5 * (whitened[i][j] + whitened[j][i]))
                .collect()
        })
        .collect();
    let mut values = symmetric_eigenvalues(&symmetric)?;
    let largest = values.first().copied().unwrap_or(0.0);
    for value in &mut values {
        if *value < 0.0 {
            if *value < -1e-10 * largest.abs().max(f64::MIN_POSITIVE) {
                return Err(MantraError::Numerical(format!(
                    "the variance of the efficient scores has an eigenvalue {value:e} below zero \
                     against the information"
                )));
            }
            *value = 0.0;
        }
    }
    Ok(values)
}

fn without_reference(df: usize, why: impl Into<String>) -> WeightedReference {
    WeightedReference {
        reference_distribution: WEIGHTED_REFERENCE_DISTRIBUTION.into(),
        weights_definition: WEIGHTED_REFERENCE_WEIGHTS.into(),
        scope: WEIGHTED_REFERENCE_SCOPE.into(),
        degrees_of_freedom: df,
        weights: Vec::new(),
        p_value: None,
        truncation_bound: None,
        critical_values: Vec::new(),
        bootstrap: None,
        withheld: Some(why.into()),
    }
}

/// The weighted reference of `result`, a score test of `partition` from `inputs`.
///
/// A reference is withheld, by name and with the reference itself absent, where there are fewer
/// subjects than tested coordinates, where the efficient information has no Cholesky factor (the
/// test has no statistic then), where the variance of the efficient scores is not of full rank
/// against it (a zero weight is a direction the data's scores never vary in: the reference would
/// silently have fewer degrees of freedom), or where the weights' spread is beyond the series.
pub fn weighted_reference(
    inputs: &ScoreTestInputs,
    partition: &ScoreTestPartition,
    result: &ScoreTestResult,
    request: &WeightedReferenceRequest,
) -> Result<WeightedReference> {
    for level in &request.levels {
        if !(*level > 0.0 && *level < 1.0) {
            return Err(MantraError::Validation(format!(
                "a critical value's level must lie in (0, 1), got {level}"
            )));
        }
    }
    let df = result.degrees_of_freedom;
    let Some(statistic) = result.statistic else {
        return Ok(without_reference(
            df,
            "the score test has no statistic (its efficient information is not numerically \
             positive definite)",
        ));
    };
    let subjects = result.robust.subjects;
    if subjects < df {
        return Ok(without_reference(
            df,
            format!(
                "{subjects} subject scores cannot estimate the variance of {df} efficient scores"
            ),
        ));
    }
    let lower = cholesky(&result.efficient_information)?;
    let weights = match weights_of(&lower, &result.robust.covariance) {
        Ok(weights) => weights,
        Err(error) => return Ok(without_reference(df, error.to_string())),
    };
    let smallest = weights.last().copied().unwrap_or(0.0);
    if smallest <= 1e-10 * weights[0] {
        return Ok(without_reference(
            df,
            format!(
                "the variance of the efficient scores is not of full rank against the information \
                 (smallest weight {smallest:e} of {:e})",
                weights[0]
            ),
        ));
    }
    let law = match WeightedChiSquare::new(&weights) {
        Ok(law) => law,
        Err(error) => return Ok(without_reference(df, error.to_string())),
    };
    let critical_values = request
        .levels
        .iter()
        .map(|&level| {
            Ok(CriticalValue {
                level,
                chi_square: chi_square::quantile(1.0 - level, df)?,
                weighted: law.quantile(1.0 - level)?,
                bootstrap_interval: None,
            })
        })
        .collect::<Result<Vec<_>>>();
    let mut critical_values = match critical_values {
        Ok(values) => values,
        Err(error) => return Ok(without_reference(df, error.to_string())),
    };
    let bootstrap = match request.bootstrap {
        None => None,
        Some(spec) => Some(bootstrap_weights(
            inputs,
            partition,
            &lower,
            &request.levels,
            statistic,
            spec,
            &mut critical_values,
        )?),
    };
    Ok(WeightedReference {
        reference_distribution: WEIGHTED_REFERENCE_DISTRIBUTION.into(),
        weights_definition: WEIGHTED_REFERENCE_WEIGHTS.into(),
        scope: WEIGHTED_REFERENCE_SCOPE.into(),
        degrees_of_freedom: df,
        weights: law.weights().to_vec(),
        p_value: Some(law.sf(statistic)),
        truncation_bound: Some(law.truncation_bound()),
        critical_values,
        bootstrap,
        withheld: None,
    })
}

/// Resamples the subjects' efficient scores with replacement `spec.draws` times, keyed per draw.
fn bootstrap_weights(
    inputs: &ScoreTestInputs,
    partition: &ScoreTestPartition,
    lower: &[Vec<f64>],
    levels: &[f64],
    statistic: f64,
    spec: WeightBootstrap,
    critical_values: &mut [CriticalValue],
) -> Result<WeightBootstrapSummary> {
    if spec.draws == 0 {
        return Err(MantraError::Validation(
            "a weight bootstrap needs at least one draw".into(),
        ));
    }
    let scores = partitioned_scores(inputs, partition)?.subject_efficient;
    let subjects = scores.len();
    let df = lower.len();
    let mut weights: Vec<Vec<f64>> = vec![Vec::new(); df];
    let mut critical: Vec<Vec<f64>> = vec![Vec::new(); levels.len()];
    let mut p_values = Vec::new();
    let mut failed = 0;
    for draw in 0..spec.draws {
        let mut rng = KeyedRng::new(
            spec.seed,
            None,
            draw,
            "subjects",
            "score_reference_bootstrap",
        );
        let mut variance = vec![vec![0.0; df]; df];
        for _ in 0..subjects {
            let index = ((rng.sample_uniform() * subjects as f64) as usize).min(subjects - 1);
            let u = &scores[index];
            for (a, row) in variance.iter_mut().enumerate() {
                for (c, value) in row.iter_mut().enumerate() {
                    *value += u[a] * u[c];
                }
            }
        }
        let drawn = weights_of(lower, &variance)
            .ok()
            .filter(|w| w.last().copied().unwrap_or(0.0) > 1e-10 * w[0])
            .and_then(|w| WeightedChiSquare::new(&w).ok().map(|law| (w, law)));
        let Some((w, law)) = drawn else {
            failed += 1;
            continue;
        };
        let quantiles: Result<Vec<f64>> = levels.iter().map(|l| law.quantile(1.0 - l)).collect();
        let Ok(quantiles) = quantiles else {
            failed += 1;
            continue;
        };
        for (slot, value) in weights.iter_mut().zip(&w) {
            slot.push(*value);
        }
        for (slot, value) in critical.iter_mut().zip(quantiles) {
            slot.push(value);
        }
        p_values.push(law.sf(statistic));
    }
    let interval = |values: &[f64]| -> Option<(f64, f64)> {
        let low = quantile(values, BOOTSTRAP_INTERVAL.0, QuantileType::Type7).0?;
        let high = quantile(values, BOOTSTRAP_INTERVAL.1, QuantileType::Type7).0?;
        Some((low, high))
    };
    for (value, draws) in critical_values.iter_mut().zip(&critical) {
        value.bootstrap_interval = interval(draws);
    }
    Ok(WeightBootstrapSummary {
        draws: spec.draws,
        seed: spec.seed,
        failed,
        weight_intervals: weights
            .iter()
            .map(|w| interval(w).unwrap_or((f64::NAN, f64::NAN)))
            .collect(),
        p_value_interval: interval(&p_values),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score_test::{score_test_from, ScoreTestDeclaration};

    fn declaration() -> ScoreTestDeclaration {
        ScoreTestDeclaration {
            objective: "test".into(),
            score: "test".into(),
            information_kind: "test".into(),
            information_expectation: "test".into(),
            chart: "test".into(),
            random_effect_treatment: "test".into(),
            nuisance_treatment: "test".into(),
            reference_distribution: "test".into(),
        }
    }

    /// Subjects whose scores in `(psi, lambda)` are `s_i`, against `information`.
    fn inputs(subjects: &[[f64; 2]], information: [[f64; 2]; 2]) -> ScoreTestInputs {
        let total: Vec<f64> = (0..2)
            .map(|c| subjects.iter().map(|s| s[c]).sum())
            .collect();
        ScoreTestInputs {
            parameters: vec!["psi".into(), "lambda".into()],
            score: total,
            subject_scores: subjects.iter().map(|s| s.to_vec()).collect(),
            information: information.iter().map(|r| r.to_vec()).collect(),
            declaration: declaration(),
        }
    }

    fn partition() -> ScoreTestPartition {
        ScoreTestPartition::tested(vec!["psi".into()])
    }

    #[test]
    fn one_tested_coordinate_has_the_ratio_of_the_two_variances_as_its_weight() {
        // Efficient score variance V = sum u_i^2 against I_eff: rho = V / I_eff, so the reference
        // is rho chi2_1 and its critical value is rho times the chi-square's.
        let subjects = [[1.0, 0.3], [-2.0, 0.1], [0.5, -0.2], [1.5, -0.2]];
        let data = inputs(&subjects, [[4.0, 1.0], [1.0, 2.0]]);
        let result = score_test_from(&data, &partition()).unwrap();
        let reference = weighted_reference(
            &data,
            &partition(),
            &result,
            &WeightedReferenceRequest::default(),
        )
        .unwrap();
        let rho = result.robust.covariance[0][0] / result.efficient_information[0][0];
        assert_eq!(reference.weights.len(), 1);
        assert!((reference.weights[0] - rho).abs() < 1e-13 * rho);
        let critical = &reference.critical_values[0];
        assert!((critical.weighted - rho * critical.chi_square).abs() < 1e-8);
        let statistic = result.statistic.unwrap();
        assert!((reference.p_value.unwrap() - chi_square::sf(statistic / rho, 1)).abs() < 1e-13);
    }

    #[test]
    fn a_variance_equal_to_the_information_has_unit_weights() {
        // V = I_eff exactly (two independent coordinates, scores whose outer products sum to the
        // information): the reference is the chi-square.
        let subjects = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, -2.0, 0.0],
        ];
        let data = ScoreTestInputs {
            parameters: vec!["a".into(), "b".into(), "n".into()],
            score: vec![0.0; 3],
            subject_scores: subjects.iter().map(|s| s.to_vec()).collect(),
            information: vec![
                vec![2.0, 0.0, 0.0],
                vec![0.0, 8.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ],
            declaration: declaration(),
        };
        let partition = ScoreTestPartition::tested(vec!["a".into(), "b".into()]);
        let result = score_test_from(&data, &partition).unwrap();
        let reference = weighted_reference(
            &data,
            &partition,
            &result,
            &WeightedReferenceRequest::default(),
        )
        .unwrap();
        assert_eq!(reference.weights.len(), 2);
        assert!(reference.weights.iter().all(|w| (w - 1.0).abs() < 1e-12));
        let critical = &reference.critical_values[0];
        assert!((critical.weighted - critical.chi_square).abs() < 1e-8);
    }

    #[test]
    fn a_variance_proportional_to_a_correlated_information_has_equal_weights() {
        // L = [[sqrt2, 0], [1/sqrt2, sqrt(3/2)]] is the factor of [[2, 1], [1, 2]]; the efficient
        // information below is twice that, a correlated matrix, so a wrong whitening shows.
        let c = 3.0_f64;
        let l = [[2f64.sqrt(), 0.0], [1.0 / 2f64.sqrt(), 1.5f64.sqrt()]];
        let z = [
            [c.sqrt(), 0.0],
            [-c.sqrt(), 0.0],
            [0.0, c.sqrt()],
            [0.0, -c.sqrt()],
        ];
        let subjects: Vec<Vec<f64>> = z
            .iter()
            .map(|z| {
                vec![
                    l[0][0] * z[0] + l[0][1] * z[1],
                    l[1][0] * z[0] + l[1][1] * z[1],
                    0.0,
                ]
            })
            .collect();
        let data = ScoreTestInputs {
            parameters: vec!["a".into(), "b".into(), "n".into()],
            score: vec![0.0; 3],
            subject_scores: subjects,
            information: vec![
                vec![4.0, 2.0, 0.0],
                vec![2.0, 4.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ],
            declaration: declaration(),
        };
        // Two subjects per axis make sum z z' = 2c I_2, so V = 2c L L' = c I_eff: weights c.
        let partition = ScoreTestPartition::tested(vec!["a".into(), "b".into()]);
        let result = score_test_from(&data, &partition).unwrap();
        let reference = weighted_reference(
            &data,
            &partition,
            &result,
            &WeightedReferenceRequest::default(),
        )
        .unwrap();
        assert_eq!(reference.weights.len(), 2);
        for weight in &reference.weights {
            assert!((weight - c).abs() < 1e-12, "{:?}", reference.weights);
        }
    }

    #[test]
    fn the_weights_do_not_depend_on_the_units_of_a_coordinate() {
        let subjects = [[1.0, 0.3], [-2.0, 0.1], [0.5, -0.2], [1.5, -0.2]];
        let base = inputs(&subjects, [[4.0, 1.0], [1.0, 2.0]]);
        let scale = [2f64.powi(18), 2f64.powi(-12)];
        let scaled = ScoreTestInputs {
            score: base.score.iter().zip(scale).map(|(s, d)| s / d).collect(),
            subject_scores: base
                .subject_scores
                .iter()
                .map(|s| s.iter().zip(scale).map(|(s, d)| s / d).collect())
                .collect(),
            information: (0..2)
                .map(|i| {
                    (0..2)
                        .map(|j| base.information[i][j] / (scale[i] * scale[j]))
                        .collect()
                })
                .collect(),
            ..base.clone()
        };
        let one = score_test_from(&base, &partition()).unwrap();
        let two = score_test_from(&scaled, &partition()).unwrap();
        let request = WeightedReferenceRequest::default();
        let a = weighted_reference(&base, &partition(), &one, &request).unwrap();
        let b = weighted_reference(&scaled, &partition(), &two, &request).unwrap();
        assert!((a.weights[0] / b.weights[0] - 1.0).abs() < 1e-12);
        assert!((a.p_value.unwrap() - b.p_value.unwrap()).abs() < 1e-12);
    }

    #[test]
    fn a_reference_is_withheld_by_name_without_the_subjects_or_the_rank_it_needs() {
        let one = [[1.0, 0.1]];
        let data = inputs(&one, [[4.0, 1.0], [1.0, 2.0]]);
        let partition = ScoreTestPartition::tested(vec!["psi".into(), "lambda".into()]);
        let result = score_test_from(&data, &partition).unwrap();
        let reference = weighted_reference(
            &data,
            &partition,
            &result,
            &WeightedReferenceRequest::default(),
        )
        .unwrap();
        assert!(reference
            .withheld
            .as_deref()
            .unwrap()
            .contains("subject scores"));
        // Two subjects with proportional efficient scores: V has rank one for two coordinates.
        let rank_one = inputs(&[[1.0, 0.5], [2.0, 1.0]], [[4.0, 1.0], [1.0, 2.0]]);
        let result = score_test_from(&rank_one, &partition).unwrap();
        let reference = weighted_reference(
            &rank_one,
            &partition,
            &result,
            &WeightedReferenceRequest::default(),
        )
        .unwrap();
        assert!(reference.weights.is_empty());
        assert!(
            reference.withheld.as_deref().unwrap().contains("full rank"),
            "{:?}",
            reference.withheld
        );
        assert!(weighted_reference(
            &rank_one,
            &partition,
            &result,
            &WeightedReferenceRequest {
                levels: vec![1.5],
                bootstrap: None
            }
        )
        .is_err());
    }

    #[test]
    fn the_bootstrap_is_seeded_and_brackets_the_estimate() {
        let subjects: Vec<[f64; 2]> = (0..40)
            .map(|i| {
                let x = mantra_types::math::sin(i as f64 * 0.7) * 1.5;
                [x, 0.2 * mantra_types::math::cos(i as f64)]
            })
            .collect();
        let data = inputs(&subjects, [[3.0, 0.2], [0.2, 2.0]]);
        let result = score_test_from(&data, &partition()).unwrap();
        let request = WeightedReferenceRequest {
            levels: vec![0.05],
            bootstrap: Some(WeightBootstrap {
                draws: 200,
                seed: 7,
            }),
        };
        let a = weighted_reference(&data, &partition(), &result, &request).unwrap();
        let b = weighted_reference(&data, &partition(), &result, &request).unwrap();
        assert_eq!(a, b);
        let summary = a.bootstrap.as_ref().unwrap();
        assert_eq!(summary.failed, 0);
        let (low, high) = summary.weight_intervals[0];
        assert!(
            low < a.weights[0] && a.weights[0] < high,
            "{low} {} {high}",
            a.weights[0]
        );
        let interval = a.critical_values[0].bootstrap_interval.unwrap();
        assert!(
            interval.0 < a.critical_values[0].weighted
                && a.critical_values[0].weighted < interval.1
        );
        // A bootstrap of no draws has no interval and is refused, never reported empty.
        let none = WeightedReferenceRequest {
            levels: vec![0.05],
            bootstrap: Some(WeightBootstrap { draws: 0, seed: 7 }),
        };
        let error = weighted_reference(&data, &partition(), &result, &none)
            .unwrap_err()
            .to_string();
        assert!(error.contains("at least one draw"), "{error}");
    }
}
